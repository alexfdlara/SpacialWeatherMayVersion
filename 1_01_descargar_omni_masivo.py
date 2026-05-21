import os
import gc
import pandas as pd
import datetime
from dateutil.relativedelta import relativedelta
from sunpy.net import Fido
from sunpy.net import attrs as a
from sunpy.timeseries import TimeSeries

def descargar_cuatrimestre_omni(fecha_ini, fecha_fin, temp_dir="omni_temp"):
    """
    Descarga segura de un bloque temporal usando SunPy.
    """
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
        
    try:
        busqueda = Fido.search(
            a.Time(fecha_ini, fecha_fin),
            a.cdaweb.Dataset('OMNI2_H0_MRG1HR')
        )
        
        if len(busqueda[0]) == 0:
            return None
            
        archivos = Fido.fetch(busqueda, path=temp_dir)
        if len(archivos) == 0:
            return None
            
        lista_dataframes = []
        for archivo in archivos:
            ts = TimeSeries(archivo)
            df_temporal = ts.to_dataframe()
            lista_dataframes.append(df_temporal)
            del ts  # libera el handle del CDF antes de intentar borrar en Windows

        gc.collect()  # fuerza la liberación de handles pendientes
        df_completo = pd.concat(lista_dataframes)
        
        # Diccionario TFG — incluye nombres alternativos que usa CDAWeb según versión
        columnas_interes = {
            # ── Variables base (ya descargadas) ──────────────────────────────
            'V':            'Vel_Viento_km_s',
            'BZ_GSM':       'Bz_nT',
            'DST':          'Dst_index',
            'N':            'Densidad_Protones_N_cm3',
            'P':            'Presion_Flujo_nPa',
            'Pressure':     'Presion_Flujo_nPa',
            'T':            'Temperatura_K',
            # ── IMF ampliado ──────────────────────────────────────────────────
            'BY_GSM':       'By_nT',             # componente Y del IMF en GSM
            'ABS_B':        'B_total_nT',        # módulo escalar |B| del IMF
            # ── Índices de actividad ──────────────────────────────────────────
            'AE':           'AE_index',          # electrojet auroral
            # ── Composición / estado del plasma ──────────────────────────────
            'Ratio':        'Ratio_Alfa_Proton', # ratio Na/Np (alfa/protones)
            'Beta':         'Plasma_Beta',       # β del plasma
            'Mach_num':     'Mach_Alfven',       # número de Mach Alfvénico
            # ── Índice solar ──────────────────────────────────────────────────
            'F10_INDEX':    'F107_solar',        # flujo solar F10.7
        }

        cols_existentes = [col for col in columnas_interes.keys() if col in df_completo.columns]
        df_limpio = df_completo[cols_existentes].rename(columns=columnas_interes).copy()
        # Eliminar duplicados de columna si tanto 'P' como 'Pressure' estaban presentes
        df_limpio = df_limpio.loc[:, ~df_limpio.columns.duplicated()]
        
        # Limpieza de nulos físicos con el fill value exacto de cada columna OMNI2_H0_MRG1HR
        # IMPORTANTE: un umbral genérico > 9000 destruiría la Temperatura real (típica: 10.000-1.000.000 K)
        fill_thresholds = {
            # ── Variables base (obligatorias) ────────────────────────────────
            'Vel_Viento_km_s':         9000,      # fill = 9999.9 km/s
            'Bz_nT':                   9000,      # fill = 9999.9 nT
            'Dst_index':               99000,     # fill = 99999 nT
            'Densidad_Protones_N_cm3': 900,       # fill = 999.9 #/cm³
            'Presion_Flujo_nPa':       90,        # fill = 99.99 nPa
            'Temperatura_K':           9_000_000, # fill = 9999999 K
            # ── Variables nuevas (opcionales) ────────────────────────────────
            'By_nT':              9000,   # fill = 9999.9 nT
            'B_total_nT':          900,   # fill = 999.9 nT
            'AE_index':           9000,   # fill = 9999 nT
            'Ratio_Alfa_Proton':  9,      # fill = 9.999
            'Plasma_Beta':        900,    # fill = 999.99
            'Mach_Alfven':        900,    # fill = 999.9
            'F107_solar':         900,    # fill = 999.9 (valores reales: 65–300 u.f.)
        }
        for col, umbral in fill_thresholds.items():
            if col in df_limpio.columns:
                df_limpio.loc[df_limpio[col] >= umbral, col] = pd.NA

        # Interpolación lineal para huecos cortos (≤5 h)
        df_limpio = df_limpio.interpolate(method='linear', limit=5)

        # Variables base: si siguen con NaN, descartar la fila
        cols_obligatorias = ['Vel_Viento_km_s', 'Bz_nT', 'Dst_index',
                             'Densidad_Protones_N_cm3', 'Temperatura_K']
        df_limpio = df_limpio.dropna(
            subset=[c for c in cols_obligatorias if c in df_limpio.columns]
        )

        # Variables opcionales: rellenar huecos restantes con la mediana del bloque
        # (Na/Np, AE, Beta y Mach tienen lagunas frecuentes en ACE; no penalizar el dataset)
        cols_opcionales = ['By_nT', 'B_total_nT', 'AE_index', 'Ratio_Alfa_Proton',
                           'Plasma_Beta', 'Mach_Alfven', 'F107_solar', 'Presion_Flujo_nPa']
        for col in cols_opcionales:
            if col in df_limpio.columns and df_limpio[col].isna().any():
                df_limpio[col] = df_limpio[col].fillna(df_limpio[col].median())

        df_limpio.index.name = 'Fecha_Tierra'
        
        # Borrar archivos temporales descargados por Sunpy para no llenar el disco duro
        for archivo in archivos:
            try:
                if os.path.exists(archivo):
                    os.remove(archivo)
            except OSError:
                pass  # Windows puede mantener el handle; se limpiará al inicio de la siguiente ejecución
                
        return df_limpio
        
    except Exception as e:
        print(f"Error en bloque {fecha_ini}: {e}")
        return None

def obtener_ultima_fecha_csv(archivo_maestro):
    """Lee la última fecha válida del CSV sin cargar todo en RAM. Tolerante a filas corruptas."""
    try:
        ultima_fecha = None
        for chunk in pd.read_csv(archivo_maestro, usecols=[0], header=0,
                                  chunksize=5000, on_bad_lines='skip'):
            chunk.columns = ['Fecha_Tierra']
            chunk['Fecha_Tierra'] = pd.to_datetime(chunk['Fecha_Tierra'], errors='coerce')
            validos = chunk['Fecha_Tierra'].dropna()
            if not validos.empty:
                ultima_fecha = validos.iloc[-1]
        return ultima_fecha
    except Exception:
        return None


def ejecutar_descarga_historica(año_inicio=2010, año_fin=2021, meses_salto=6):
    print("="*50)
    print(f"INICIANDO DESCARGA HISTÓRICA MASIVA ({año_inicio}-{año_fin})")
    print(f"Bloques de {meses_salto} meses (coincide con la granularidad CDF de CDAWeb).")
    print("="*50)

    # Limpiar CDF residuales de ejecuciones anteriores para evitar WinError 32
    temp_dir = "omni_temp"
    if os.path.exists(temp_dir):
        for f in os.listdir(temp_dir):
            if f.endswith(".cdf"):
                try:
                    os.remove(os.path.join(temp_dir, f))
                except OSError:
                    pass
        print(f"[LIMPIEZA] {temp_dir}/ purgado de CDF residuales.")

    archivo_maestro = "OMNI_Historico_Masivo.csv"

    append_mode = os.path.exists(archivo_maestro)
    fecha_reanudacion = None
    if append_mode:
        fecha_reanudacion = obtener_ultima_fecha_csv(archivo_maestro)
        if fecha_reanudacion is not None:
            print(f"CSV existente detectado. Última fecha registrada: {fecha_reanudacion}")
            print("Los bloques ya cubiertos se saltarán automáticamente.")
        else:
            print("CSV existente pero no se pudo leer la fecha. Se añadirá al final.")

    fecha_actual = pd.to_datetime(f"{año_inicio}-01-01")
    fecha_limite = pd.to_datetime(f"{año_fin}-12-31")

    df_totales_descargados = 0

    while fecha_actual < fecha_limite:
        # Calcular los bordes del bloque (Ej: 1 Enero al 28 Febrero)
        siguiente_salto = fecha_actual + pd.DateOffset(months=meses_salto)
        fecha_fin_bloque = min(siguiente_salto - datetime.timedelta(days=1), fecha_limite)
        
        str_ini = fecha_actual.strftime("%Y-%m-%d")
        str_fin = fecha_fin_bloque.strftime("%Y-%m-%d")

        # Saltar bloques ya completamente cubiertos en el CSV
        if fecha_reanudacion is not None and siguiente_salto <= fecha_reanudacion:
            print(f"   [SKIP] {str_ini} → {str_fin} ya cubierto.")
            fecha_actual = siguiente_salto
            continue

        print(f"\n-> Descargando Bloque: {str_ini} a {str_fin}...")
        df_bloque = descargar_cuatrimestre_omni(str_ini, str_fin)
        
        if df_bloque is not None and len(df_bloque) > 0:
            # Guardado progresivo al disco duro instantáneo
            header = not append_mode  # Escribir la cabecera solo si es la primera vez
            df_bloque.to_csv(archivo_maestro, mode='a', header=header)
            append_mode = True # A partir de aquí, todo es append
            
            df_totales_descargados += len(df_bloque)
            print(f"   [OK] +{len(df_bloque)} horas guardadas en el disco.")
        else:
            print(f"   [AVISO] Datos vacíos en este bloque.")
            
        fecha_actual = siguiente_salto
        
    print("="*50)
    print(f"¡EXTRACCIÓN MASIVA TERMINADA!")
    print(f"Depositado el histórico en: '{archivo_maestro}'. Total de {df_totales_descargados} horas espaciales recopiladas.")

    # Verificación final de columnas
    df_verificacion = pd.read_csv(archivo_maestro, nrows=1, on_bad_lines='skip')
    columnas_presentes = list(df_verificacion.columns)
    print(f"Columnas en el CSV: {columnas_presentes}")

    checks = {
        'Presion_Flujo_nPa': 'Corrección de tiempo de viaje por presión disponible.',
        'By_nT':             'Componente By GSM presente.',
        'B_total_nT':        'Módulo |B| presente.',
        'AE_index':          'Índice AE presente.',
        'Ratio_Alfa_Proton': 'Ratio alfa/protones presente.',
        'Plasma_Beta':       'Plasma Beta presente.',
        'Mach_Alfven':       'Mach Alfvénico presente.',
        'F107_solar':        'F10.7 presente.',
    }
    for col, msg in checks.items():
        estado = "OK" if col in columnas_presentes else "AUSENTE (CDAWeb no lo devolvió en esta descarga)"
        print(f"  {estado} — {col}: {msg}")

    print("Siguiente paso: python 12_alinear_dataset_mejorado.py")
    
def diagnosticar_columnas_disponibles(fecha_ini="2015-06-01", fecha_fin="2015-06-30",
                                       temp_dir="omni_temp"):
    """
    Descarga 1 mes y vuelca TODOS los nombres de columna del CDF sin ningún filtro.
    Uso: python 1_01_descargar_omni_masivo.py --diagnostico
    """
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
    print(f"Descargando 1 mes de diagnóstico ({fecha_ini} → {fecha_fin})...")
    busqueda = Fido.search(
        a.Time(fecha_ini, fecha_fin),
        a.cdaweb.Dataset('OMNI2_H0_MRG1HR')
    )
    if len(busqueda[0]) == 0:
        print("No se encontraron datos en CDAWeb para ese periodo.")
        return
    archivos = Fido.fetch(busqueda, path=temp_dir)
    if not archivos:
        print("Fido.fetch no devolvió archivos.")
        return
    ts = TimeSeries(archivos[0])
    df = ts.to_dataframe()
    print(f"\nColumnas disponibles en OMNI2_H0_MRG1HR — {len(df.columns)} variables:")
    print(f"{'Nombre columna':<45} {'Ejemplo de valor'}")
    print("-" * 70)
    for col in sorted(df.columns):
        valores = df[col].dropna()
        ejemplo = f"{valores.iloc[0]:.4g}" if not valores.empty else "todo NaN"
        print(f"  {col:<43} {ejemplo}")
    for archivo in archivos:
        if os.path.exists(archivo):
            os.remove(archivo)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--diagnostico':
        diagnosticar_columnas_disponibles()
    else:
        ejecutar_descarga_historica(año_inicio=2010, año_fin=2021)
