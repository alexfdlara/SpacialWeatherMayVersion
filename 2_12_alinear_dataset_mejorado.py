import pandas as pd
import numpy as np
import s3fs
import zarr
import os


def alinear_omni_sdo_mejorado(archivo_omni_csv, ruta_zarr_aia, años_a_procesar, max_tolerancia_horas=6):
    """
    Alinea el dataset OMNI-SDO con corrección de tiempo de viaje mejorada.

    Mejora respecto a 02_alinear_dataset_masivo.py:
    - La versión original usa aproximación balística pura:
        t_viaje = 148.5e6 / V  (velocidad constante, trayectoria recta)

    - Esta versión añade corrección por presión dinámica del plasma solar.
      El viento solar se desacelera al encontrar plasma más lento o más denso
      por delante. Una presión alta indica mayor densidad/velocidad → más
      frenado → mayor tiempo de tránsito real. La corrección es:

        factor_presion   = 1 + 0.15 * (P - P_media) / P_std
        t_viaje_corregido = (148.5e6 / V) * factor_presion

      donde P_media y P_std se calculan sobre el conjunto completo, lo que
      hace el factor adimensional e independiente de las unidades de presión.
    """
    print(f"Cargando OMNI Maestro desde: {archivo_omni_csv}")
    df_omni_total = pd.read_csv(archivo_omni_csv)

    # Eliminar timezone para garantizar comparaciones homogéneas con el zarr (tz-naive)
    df_omni_total['Fecha_Tierra'] = pd.to_datetime(df_omni_total['Fecha_Tierra'], utc=True).dt.tz_convert(None)

    n_raw = len(df_omni_total)
    df_omni_total = df_omni_total.drop_duplicates(subset=['Fecha_Tierra'])
    if len(df_omni_total) < n_raw:
        print(f"  AVISO: eliminados {n_raw - len(df_omni_total)} duplicados del CSV OMNI.")
    print(f"  Registros OMNI únicos cargados: {len(df_omni_total)}")

    # ===========================================================
    # FILTRADO DE VARIABLES FÍSICAS
    # ===========================================================
    tiene_presion = 'Presion_Flujo_nPa' in df_omni_total.columns

    if tiene_presion:
        df_omni_total = df_omni_total.dropna(subset=['Vel_Viento_km_s', 'Presion_Flujo_nPa'])
        df_omni_total = df_omni_total[
            (df_omni_total['Vel_Viento_km_s'] > 0) &
            (df_omni_total['Vel_Viento_km_s'] < 2000) &
            (df_omni_total['Presion_Flujo_nPa'] > 0) &
            (df_omni_total['Presion_Flujo_nPa'] < 90)   # fill value = 99.99 nPa
        ].copy()
    else:
        print("  AVISO: columna 'Presion_Flujo_nPa' no encontrada en el CSV.")
        print("  El CSV fue descargado sin esa variable. Usando corrección balística pura.")
        df_omni_total = df_omni_total.dropna(subset=['Vel_Viento_km_s'])
        df_omni_total = df_omni_total[
            (df_omni_total['Vel_Viento_km_s'] > 0) &
            (df_omni_total['Vel_Viento_km_s'] < 2000)
        ].copy()

    distancia_km = 148.5e6

    # ===========================================================
    # CORRECCIÓN POR PRESIÓN DINÁMICA
    # ===========================================================
    if tiene_presion:
        P_media = df_omni_total['Presion_Flujo_nPa'].mean()
        P_std   = df_omni_total['Presion_Flujo_nPa'].std()
        print(f"\n  Presión dinámica — media: {P_media:.3f} nPa | std: {P_std:.3f} nPa")

        factor_presion = 1.0 + 0.15 * (df_omni_total['Presion_Flujo_nPa'] - P_media) / P_std
        print(f"  Factor de corrección — min: {factor_presion.min():.3f} | "
              f"max: {factor_presion.max():.3f} | media: {factor_presion.mean():.3f}")
    else:
        factor_presion = 1.0   # fallback balístico puro
        P_media, P_std = None, None

    # Tiempo de viaje corregido (en segundos)
    df_omni_total['Tiempo_Viaje_Segundos'] = (distancia_km / df_omni_total['Vel_Viento_km_s']) * factor_presion
    df_omni_total['Tiempo_Viaje'] = pd.to_timedelta(df_omni_total['Tiempo_Viaje_Segundos'], unit='s')
    df_omni_total['Fecha_Sol_Estimada'] = df_omni_total['Fecha_Tierra'] - df_omni_total['Tiempo_Viaje']

    if tiene_presion:
        t_balistico = distancia_km / df_omni_total['Vel_Viento_km_s']
        delta_horas = (df_omni_total['Tiempo_Viaje_Segundos'] - t_balistico) / 3600
        print(f"  Corrección temporal media respecto a balístico puro: "
              f"{delta_horas.mean():+.2f} h | std: {delta_horas.std():.2f} h")

    # Extraemos el año solar para partir el dataset
    df_omni_total['Año_Solar'] = df_omni_total['Fecha_Sol_Estimada'].dt.year

    # ===========================================================
    # ALINEACIÓN AÑO POR AÑO (igual que en 02_alinear_dataset_masivo.py)
    # ===========================================================
    print("\nConectando a AWS S3 (Zarr) para leer los metadatos de Misión...")
    fs = s3fs.S3FileSystem(anon=True)
    store_aia = s3fs.S3Map(root=ruta_zarr_aia, s3=fs, check=False)
    cubo_aia = zarr.open(store_aia, mode='r')

    lista_dataframes_alineados = []

    for año in años_a_procesar:
        año_str = str(año)
        print(f"\n--- Procesando alineación orbital para el año {año_str} ---")

        # Incluir ±5 días de margen para no perder datos en fronteras de año
        margen = pd.Timedelta(days=5)
        inicio_ventana = pd.Timestamp(f"{año_str}-01-01") - margen
        fin_ventana    = pd.Timestamp(f"{año_str}-12-31 23:59") + margen
        df_omni_ano = df_omni_total[
            (df_omni_total['Fecha_Sol_Estimada'] >= inicio_ventana) &
            (df_omni_total['Fecha_Sol_Estimada'] <= fin_ventana)
        ].copy()

        if len(df_omni_ano) == 0:
            print(f"Sin datos OMNI teóricos para {año}.")
            continue

        df_omni_ano = df_omni_ano.sort_values('Fecha_Sol_Estimada')

        try:
            num_imagenes_ano = cubo_aia[año_str]["171A"].shape[0]

            if "Timestamp" in cubo_aia[año_str]:
                raw_ts = cubo_aia[año_str]["Timestamp"][:]
                fechas_sdo = pd.to_datetime(raw_ts, utc=True).tz_convert(None)
                print(f"  Usando {len(fechas_sdo)} timestamps REALES del zarr para {año_str}.")
            elif "time" in cubo_aia[año_str]:
                raw_ts = cubo_aia[año_str]["time"][:]
                fechas_sdo = pd.to_datetime(raw_ts, unit='s', utc=True).tz_convert(None)
                print(f"  Usando {len(fechas_sdo)} timestamps REALES (time) del zarr para {año_str}.")
            else:
                fechas_sdo = pd.date_range(
                    start=f"{año_str}-01-01",
                    end=f"{año_str}-12-31 23:59",
                    periods=num_imagenes_ano
                )
                print(f"  AVISO: timestamps reales no encontrados. Usando {len(fechas_sdo)} timestamps sintéticos para {año_str}.")

            df_sdo = pd.DataFrame({
                'Fecha_Sol_Original': fechas_sdo,
                'Indice_Zarr_AIA': range(num_imagenes_ano),
                'Año_Zarr': año
            })
            df_sdo = df_sdo.sort_values('Fecha_Sol_Original').reset_index(drop=True)

            fechas_col = pd.to_datetime(df_sdo['Fecha_Sol_Original'])
            df_sdo['Fecha_Sol_Original'] = (fechas_col.dt.tz_convert(None)
                                            if fechas_col.dt.tz is not None
                                            else fechas_col)

            # Normalizar ambas claves a ns para merge_asof (pandas moderno usa us por defecto)
            df_omni_ano['Fecha_Sol_Estimada'] = df_omni_ano['Fecha_Sol_Estimada'].astype('datetime64[ns]')
            df_sdo['Fecha_Sol_Original'] = df_sdo['Fecha_Sol_Original'].astype('datetime64[ns]')

            dataset_alineado = pd.merge_asof(
                left=df_omni_ano,
                right=df_sdo,
                left_on='Fecha_Sol_Estimada',
                right_on='Fecha_Sol_Original',
                direction='nearest',
                tolerance=pd.Timedelta(f'{max_tolerancia_horas}h')
            )

            n_inicial = len(dataset_alineado)
            dataset_alineado = dataset_alineado.dropna(subset=['Indice_Zarr_AIA'])
            n_final = len(dataset_alineado)

            print(f"Se encontraron {n_final} imágenes válidas de SDO para las {n_inicial} peticiones OMNI.")
            dataset_alineado['Indice_Zarr_AIA'] = dataset_alineado['Indice_Zarr_AIA'].astype(int)
            lista_dataframes_alineados.append(dataset_alineado)

        except Exception as e:
            print(f"Fallo grave leyendo metadatos de {año_str} en Zarr: {e}")
            continue

    if len(lista_dataframes_alineados) > 0:
        dataset_final = pd.concat(lista_dataframes_alineados)

        n_antes = len(dataset_final)
        dataset_final = dataset_final.drop_duplicates(subset=['Fecha_Tierra']).reset_index(drop=True)
        n_despues = len(dataset_final)
        if n_antes != n_despues:
            print(f"Eliminados {n_antes - n_despues} duplicados por solapamiento en fronteras de año.")

        dataset_final = dataset_final.sort_values('Fecha_Tierra').reset_index(drop=True)
        archivo_salida = f"Dataset_Masivo_Alineado_Mejorado_{años_a_procesar[0]}_{años_a_procesar[-1]}.csv"
        dataset_final.to_csv(archivo_salida, index=False)
        print(f"\n¡ALINEACIÓN MEJORADA COMPLETADA!")
        print(f"Guardado como '{archivo_salida}' con {len(dataset_final)} ventanas válidas.")
        if P_media is not None:
            print(f"(Corrección por presión dinámica aplicada — P_media={P_media:.3f} nPa, P_std={P_std:.3f} nPa)")
        else:
            print("(Corrección balística pura — Presion_Flujo_nPa no disponible en el CSV)")
    else:
        print("No se logró alinear ningún dato.")


if __name__ == "__main__":
    RUTA_AWS_AIA = 's3://gov-nasa-hdrl-data1/contrib/fdl-sdoml/fdl-sdoml-v2/sdomlv2.zarr/'
    ARCHIVO_OMNI = 'OMNI_Historico_Masivo.csv'

    if os.path.exists(ARCHIVO_OMNI):
        alinear_omni_sdo_mejorado(ARCHIVO_OMNI, RUTA_AWS_AIA, años_a_procesar=list(range(2010, 2021)))
    else:
        print(f"No se encontró el archivo maestro {ARCHIVO_OMNI}.")
