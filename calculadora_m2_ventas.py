# -*- coding: utf-8 -*-
"""
Created on Tue Sep 30 15:33:25 2025

@author: everde
"""


import ast
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import streamlit as st

# ============
# 1) FUNCIONES BASE (con pequeños fixes)
# ============

def crear_data():
    divisiones = ["HOMBRE", "MUJER"]
    departamentos = [1, 2]
    marca = [1000]
    tiendas = list(range(1, 31))

    data = []
    for d in divisiones:
        for dep in departamentos:
            for m in marca:
                for t in tiendas:
                    ventas = np.random.randint(1000, 2001)     # [1000,2000]
                    m2 = np.round(np.random.uniform(10, 20), 2) # [10,20]
                    data.append([d, dep, m, t, ventas, m2])

    df = pd.DataFrame(
        data,
        columns=["DIVISION", "CODDPTO", "CODMARCA", "COD_TDA", "VENTAS", "m2"]
    )
    return df

def estimar(tabla, x, y, alpha=0.05):
    # Evitar SettingWithCopy
    t = tabla[[x, y]].dropna().copy()

    # Crear variables logarítmicas
    t['x_ln'] = np.log(t[x])
    t['y_ln'] = np.log(t[y])

    # Matriz de diseño con intercepto
    X = sm.add_constant(t['x_ln'])
    modelo = sm.OLS(t['y_ln'], X).fit()

    # Coeficientes
    intercepto = modelo.params['const']
    coef = modelo.params['x_ln']

    # Intervalos de confianza del coeficiente
    conf_int = modelo.conf_int(alpha=alpha)
    lim_inf, lim_sup = conf_int.loc['x_ln']

    # Estadísticos
    r2_ajustado = modelo.rsquared_adj
    nobs = int(modelo.nobs)

    return coef, intercepto, lim_inf, lim_sup, r2_ajustado, nobs

def selector_marca_dep_div(tabla, x, y, alpha, min_obs, marca, dep, div, df_salida):
    if len(tabla) < min_obs:
        df_salida.append({
            "DIVISION": div,
            "CODDPTO": dep,
            "CODMARCA": marca,
            "coef": 0.0,
            "intercepto": 0.0,
            "lim_inf": 0.0,
            "lim_sup": 0.0,
            "r2_aj": 0.0,
            "obs": int(len(tabla))
        })
    else:
        coef, intercepto, lim_inf, lim_sup, r2_ajustado, nobs = estimar(tabla, x, y, alpha)
        df_salida.append({
            "DIVISION": div,
            "CODDPTO": dep,
            "CODMARCA": marca,
            "coef": float(coef),
            "intercepto": float(intercepto),
            "lim_inf": float(lim_inf),
            "lim_sup": float(lim_sup),
            "r2_aj": float(r2_ajustado),
            "obs": int(nobs)
        })
    return df_salida

def estimar_marcas_data(tabla, x, y, alpha, marcas, nobs_min):
    base_metricas_rows = []

    for mar in marcas:
        marca_df = tabla[tabla["CODMARCA"] == mar]
        if marca_df.empty:
            # Sin filas para esta marca
            base_metricas_rows = selector_marca_dep_div(
                pd.DataFrame(columns=[x, y, "COD_TDA"]), x, y, alpha, nobs_min, mar, "all", "all", base_metricas_rows
            )
            continue

        divisiones = sorted(marca_df["DIVISION"].dropna().unique().tolist())
        departamentos = sorted(marca_df["CODDPTO"].dropna().unique().tolist())

        # Nivel: marca (all, all)
        tabla_marca = pd.pivot_table(marca_df, values=[x, y], index=["COD_TDA"], aggfunc="sum").reset_index()
        base_metricas_rows = selector_marca_dep_div(tabla_marca, x, y, alpha, nobs_min, mar, "all", "all", base_metricas_rows)

        # Nivel: marca x división
        for div in divisiones:
            tabla_div = marca_df[marca_df["DIVISION"] == div]
            tabla_div_piv = pd.pivot_table(tabla_div, values=[x, y], index=["COD_TDA"], aggfunc="sum").reset_index()
            base_metricas_rows = selector_marca_dep_div(tabla_div_piv, x, y, alpha, nobs_min, mar, "all", div, base_metricas_rows)

        # Nivel: marca x departamento (+ intersección división-departamento)
        for dep in departamentos:
            tabla_dep = marca_df[marca_df["CODDPTO"] == dep]
            tabla_dep_piv = pd.pivot_table(tabla_dep, values=[x, y], index=["COD_TDA"], aggfunc="sum").reset_index()
            base_metricas_rows = selector_marca_dep_div(tabla_dep_piv, x, y, alpha, nobs_min, mar, dep, "all", base_metricas_rows)

            div_dep = sorted(tabla_dep["DIVISION"].dropna().unique().tolist())
            for j in div_dep:
                tabla_div_dep = tabla_dep[tabla_dep["DIVISION"] == j]
                tabla_div_dep_piv = pd.pivot_table(tabla_div_dep, values=[x, y], index=["COD_TDA"], aggfunc="sum").reset_index()
                # OJO: aquí usamos 'j' (la división actual), no 'div'
                base_metricas_rows = selector_marca_dep_div(tabla_div_dep_piv, x, y, alpha, nobs_min, mar, dep, j, base_metricas_rows)

    return base_metricas_rows

def graficar(df, x, y, alpha=0.05):
    t = df[[x, y]].dropna().copy()
    t['x_ln'] = np.log(t[x])
    t['y_ln'] = np.log(t[y])

    X = sm.add_constant(t['x_ln'])
    modelo = sm.OLS(t['y_ln'], X).fit()

    pred = modelo.get_prediction(X)
    ci = pred.conf_int(alpha=alpha)

    t["y_ln_pred"] = pred.predicted_mean
    t["y_ln_lower"] = ci[:, 0]
    t["y_ln_upper"] = ci[:, 1]

    t["y_pred"]  = np.exp(t["y_ln_pred"])
    t["y_lower"] = np.exp(t["y_ln_lower"])
    t["y_upper"] = np.exp(t["y_ln_upper"])

    # --- Figura 1: log-log
    t1 = t.sort_values("x_ln")
    fig_1, ax_1 = plt.subplots(figsize=(8, 5))
    ax_1.scatter(t1["x_ln"], t1["y_ln"], alpha=0.7, label="Datos reales")
    ax_1.plot(t1["x_ln"], t1['y_ln_pred'], label="Línea de regresión")
    ax_1.fill_between(t1["x_ln"], t1["y_ln_lower"], t1["y_ln_upper"], alpha=0.3, label="IC 95%")
    ax_1.set_xlabel(f"Ln_{x}")
    ax_1.set_ylabel(f"Ln_{y}")
    ax_1.set_title(f"Scatter y línea (escala log): Ln_{y} vs Ln_{x}")
    ax_1.legend()
    ax_1.grid(True, linestyle="--", alpha=0.5)

    # --- Figura 2: escala original
    t2 = t.sort_values(x)
    fig_2, ax_2 = plt.subplots(figsize=(8, 5))
    ax_2.scatter(t2[x], t2[y], alpha=0.7, label="Datos reales")
    ax_2.plot(t2[x], t2['y_pred'], label="Línea de regresión")
    ax_2.fill_between(t2[x], t2["y_lower"], t2["y_upper"], alpha=0.3, label="IC 95%")
    ax_2.set_xlabel(x)
    ax_2.set_ylabel(y)
    ax_2.set_title(f"Scatter y línea: {y} vs {x}")
    ax_2.legend()
    ax_2.grid(True, linestyle="--", alpha=0.5)

    return fig_1, fig_2

def estimar_nivel(tabla, x, y, alpha, marca, dep, div, min_obs):
    df_salida = []
    if dep == "all" and div == "all":
        df = tabla[tabla["CODMARCA"] == marca]
    elif dep == "all":
        df = tabla[(tabla["CODMARCA"] == marca) & (tabla["DIVISION"] == div)]
    elif div == "all":
        df = tabla[(tabla["CODMARCA"] == marca) & (tabla["CODDPTO"] == dep)]
    else:
        df = tabla[(tabla["CODMARCA"] == marca) & (tabla["CODDPTO"] == dep) & (tabla["DIVISION"] == div)]

    if df.empty:
        return "No hay datos o error en los inputs"

    df_piv = pd.pivot_table(df, values=[x, y], index="COD_TDA", aggfunc="sum").reset_index()
    df_salida = selector_marca_dep_div(df_piv, x, y, alpha, min_obs, marca, dep, div, df_salida)

    if len(df_piv) >= min_obs:
        fig_1, fig_2 = graficar(df_piv, x, y, alpha)
        return df_salida, fig_1, fig_2
    else:
        return "No hay datos suficientes (min_obs no alcanzado)"

# ============
# 2) APP STREAMLIT
# ============

st.set_page_config(page_title="Estimaciones Ventas vs m2", layout="wide")

st.title("Estimaciones (Ventas vs m2) con entrada manual de datos")
st.caption("Hoja 1: estimación por nivel. Hoja 2: estimación por lista de marcas. Edita la data y ejecuta.")

# --- Sidebar: Data source
st.sidebar.header("Fuente de datos")
src = st.sidebar.radio(
    "¿Cómo cargar la base?",
    ["Generar ejemplo", "Pegar lista de listas", "Editar tabla manualmente"],
    help="Elige cómo quieres armar / cargar tu DataFrame"
)

# Session df
if "df" not in st.session_state:
    st.session_state.df = crear_data()

if src == "Generar ejemplo":
    if st.sidebar.button("Generar nueva base de ejemplo"):
        st.session_state.df = crear_data()

elif src == "Pegar lista de listas":
    st.sidebar.write("Formato: lista de filas, cada fila con 6 columnas en orden:")
    st.sidebar.code("['DIVISION','CODDPTO','CODMARCA','COD_TDA','VENTAS','m2']")
    texto = st.sidebar.text_area("Pega aquí (ej: [[\"HOMBRE\",1,1000,1,1500,10.5],[\"MUJER\",2,1000,2,1700,12.3]])", height=150)
    if st.sidebar.button("Convertir a DataFrame"):
        try:
            filas = ast.literal_eval(texto)
            df_new = pd.DataFrame(filas, columns=["DIVISION", "CODDPTO", "CODMARCA", "COD_TDA", "VENTAS", "m2"])
            st.session_state.df = df_new
            st.sidebar.success("Data cargada correctamente.")
        except Exception as e:
            st.sidebar.error(f"Error al parsear: {e}")

elif src == "Editar tabla manualmente":
    st.sidebar.write("Edita la tabla en la pestaña principal (sección 'Editor de datos').")

# ========== TABS ==========
tab1, tab2, tab3 = st.tabs(["Hoja 1: estimar_nivel", "Hoja 2: estimar_marcas_data", "Editor de datos"])

# --- TAB 3: Editor manual de datos
with tab3:
    st.subheader("Editor de datos (manual)")
    st.caption("Puedes editar directamente la tabla. Asegúrate de mantener las columnas esperadas.")
    edited = st.data_editor(
        st.session_state.df,
        use_container_width=True,
        num_rows="dynamic"
    )
    st.session_state.df = edited

    # Descargar DataFrame base (CSV)
    csv_bytes = st.session_state.df.to_csv(index=False).encode("utf-8")
    st.download_button("Descargar DataFrame base (CSV)", data=csv_bytes, file_name="base_ventas_m2.csv", mime="text/csv")

# --- TAB 1: Estimación por nivel
with tab1:
    st.subheader("Estimación por nivel (marca / dpto / división)")
    df = st.session_state.df

    colA, colB, colC, colD, colE = st.columns([1.2, 1, 1, 1, 1.4])

    with colA:
        marca_sel = st.number_input("CODMARCA", value=1000, step=1, help="Código de marca a estimar")
    with colB:
        dep_options = ["all"] + sorted([int(x) for x in pd.Series(df["CODDPTO"].dropna().unique()).tolist()])
        dep_sel = st.selectbox("CODDPTO", dep_options, index=0)
    with colC:
        div_options = ["all"] + sorted(pd.Series(df["DIVISION"].dropna().unique()).astype(str).tolist())
        div_sel = st.selectbox("DIVISION", div_options, index=0)
    with colD:
        min_obs = st.number_input("Mín. obs (tiendas)", value=5, min_value=1, step=1)
    with colE:
        alpha = st.number_input("α (confianza = 1-α)", value=0.05, min_value=0.001, max_value=0.5, step=0.01, format="%.3f")

    st.markdown("---")
    st.caption("Variables del modelo (log-log):")
    colX, colY = st.columns(2)
    with colX:
        x = st.selectbox("Variable X (predictor)", ["m2", "VENTAS"] + [c for c in df.columns if c not in ["m2", "VENTAS"]], index=0)
    with colY:
        y = st.selectbox("Variable Y (respuesta)", ["VENTAS", "m2"] + [c for c in df.columns if c not in ["m2", "VENTAS"]], index=0)

    ejecutar_1 = st.button("Ejecutar estimación (Hoja 1)")

    if ejecutar_1:
        resultado = estimar_nivel(df, x, y, alpha, int(marca_sel), dep_sel, div_sel, int(min_obs))
        if isinstance(resultado, str):
            st.error(resultado)
        else:
            base_metricas_rows, fig1, fig2 = resultado
            base_metricas = pd.DataFrame(base_metricas_rows)
            st.markdown("### Resultados")
            st.dataframe(base_metricas, use_container_width=True)

            # Descarga resultados (CSV)
            csv_out = base_metricas.to_csv(index=False).encode("utf-8")
            st.download_button("Descargar resultados (CSV)", data=csv_out, file_name="resultados_estimar_nivel.csv", mime="text/csv")

            st.markdown("### Gráficos")
            st.pyplot(fig1)
            st.pyplot(fig2)

# --- TAB 2: Estimación para lista de marcas
with tab2:
    st.subheader("Estimación por lista de marcas")
    df = st.session_state.df

    # opciones de marcas detectadas
    marcas_disponibles = sorted(pd.Series(df["CODMARCA"].dropna().unique()).astype(int).tolist())
    marcas_sel = st.multiselect("Selecciona marcas", marcas_disponibles, default=marcas_disponibles[:1])
    nobs_min = st.number_input("Mín. obs (tiendas)", value=5, min_value=1, step=1, key="nobs_min")
    alpha2 = st.number_input("α (confianza = 1-α)", value=0.05, min_value=0.001, max_value=0.5, step=0.01, format="%.3f", key="alpha2")

    st.markdown("---")
    st.caption("Variables del modelo (log-log):")
    colX2, colY2 = st.columns(2)
    with colX2:
        x2 = st.selectbox("Variable X (predictor)", ["m2", "VENTAS"] + [c for c in df.columns if c not in ["m2", "VENTAS"]], index=0, key="x2")
    with colY2:
        y2 = st.selectbox("Variable Y (respuesta)", ["VENTAS", "m2"] + [c for c in df.columns if c not in ["m2", "VENTAS"]], index=0, key="y2")

    ejecutar_2 = st.button("Ejecutar estimación (Hoja 2)")

    if ejecutar_2:
        if not marcas_sel:
            st.warning("Selecciona al menos una marca.")
        else:
            base_rows = estimar_marcas_data(df, x2, y2, alpha2, [int(m) for m in marcas_sel], int(nobs_min))
            base_metricas = pd.DataFrame(base_rows)
            st.markdown("### Resultados (todas las combinaciones)")
            st.dataframe(base_metricas, use_container_width=True)

            # Descarga CSV
            csv_out2 = base_metricas.to_csv(index=False).encode("utf-8")
            st.download_button("Descargar resultados (CSV)", data=csv_out2, file_name="resultados_estimar_marcas_data.csv", mime="text/csv")
