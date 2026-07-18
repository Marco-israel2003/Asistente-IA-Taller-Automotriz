from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

st.set_page_config(page_title="Asistente IA Taller Automotriz", page_icon="🚗", layout="wide")

BASE = Path(__file__).resolve().parent
XLSX = BASE / "data" / "Base_Datos_Taller_Automotriz_14_Semanas.xlsx"

@st.cache_data
def cargar():
    libro = pd.ExcelFile(XLSX)
    hojas = {}
    for h in libro.sheet_names:
        df = pd.read_excel(XLSX, sheet_name=h)
        df.columns = [str(c).strip().lower().replace(" ","_")
                      .replace("á","a").replace("é","e").replace("í","i")
                      .replace("ó","o").replace("ú","u").replace("ñ","n") for c in df.columns]
        hojas[h.lower()] = df
    return hojas

def moneda(x):
    return f"${x:,.2f}"

def respuesta_ia(pregunta, ordenes, fact, tecnicos, repuestos, servicios, seguimiento):
    q = pregunta.lower().strip()

    if "facturacion total" in q or "facturación total" in q or "ventas totales" in q:
        return f"La facturación total es {moneda(pd.to_numeric(fact['total'], errors='coerce').fillna(0).sum())}."

    if "ordenes" in q or "órdenes" in q:
        import re
        m = re.search(r"semana\s*(\d+)", q)
        if m:
            s = int(m.group(1))
            n = int((pd.to_numeric(ordenes["semana"], errors="coerce") == s).sum())
            return f"En la semana {s} se registraron {n} órdenes."
        if "retras" in q:
            n = int((ordenes["estado"].astype(str).str.lower() == "retrasado").sum())
            return f"Existen {n} órdenes retrasadas."
        return f"La base contiene {len(ordenes)} órdenes de trabajo."

    if "tecnico" in q or "técnico" in q:
        if "eficiente" in q or "mejor" in q:
            if "eficiencia" in tecnicos.columns:
                t = tecnicos.copy()
                t["eficiencia"] = pd.to_numeric(t["eficiencia"], errors="coerce").fillna(0)
                x = t.sort_values("eficiencia", ascending=False).iloc[0]
                nombre = x.get("tecnico", x.get("nombre", x.get("id_tecnico", "Técnico")))
                return f"El técnico con mayor eficiencia es {nombre}, con {x['eficiencia']:.2%}."
            return "No existe una columna de eficiencia en la tabla de técnicos."
        return f"Se registran {len(tecnicos)} técnicos."

    if "repuesto" in q or "inventario" in q:
        r = repuestos.copy()
        r["stock_actual"] = pd.to_numeric(r["stock_actual"], errors="coerce").fillna(0)
        r["stock_minimo"] = pd.to_numeric(r["stock_minimo"], errors="coerce").fillna(0)
        bajos = r[r["stock_actual"] <= r["stock_minimo"]]
        if bajos.empty:
            return "No existen repuestos por debajo del stock mínimo."
        return "Repuestos con stock crítico: " + ", ".join(bajos["repuesto"].astype(str).head(10)) + "."

    if "servicio" in q and ("solicit" in q or "frecuente" in q):
        conteo = ordenes["id_servicio"].value_counts().reset_index()
        conteo.columns = ["id_servicio","cantidad"]
        s = conteo.merge(servicios[["id_servicio","servicio"]], on="id_servicio", how="left")
        x = s.iloc[0]
        return f"El servicio más solicitado es {x['servicio']}, con {int(x['cantidad'])} órdenes."

    if "satisfaccion" in q or "satisfacción" in q:
        prom = pd.to_numeric(seguimiento["satisfaccion_1_5"], errors="coerce").mean()
        return f"La satisfacción promedio es {prom:.2f} sobre 5."

    if "recomend" in q or "mejorar" in q:
        atrasos = int((ordenes["estado"].astype(str).str.lower()=="retrasado").sum())
        retrabajos = int((ordenes["retrabajo"].astype(str).str.lower()=="sí").sum())
        return (f"Recomendaciones: controlar las causas de las {atrasos} órdenes retrasadas; "
                f"revisar los {retrabajos} retrabajos; asegurar repuestos críticos antes de iniciar una reparación; "
                "y realizar seguimiento postventa a todos los clientes.")

    return ("Puedo responder sobre facturación, órdenes por semana, retrasos, técnicos, "
            "inventario, servicios, satisfacción y recomendaciones.")

hojas = cargar()
ordenes = hojas["ordenes_trabajo"]
fact = hojas["facturacion"]
control = hojas["control_tecnicos"]
repuestos = hojas["repuestos"]
servicios = hojas["servicios"]
seguimiento = hojas["seguimiento_postventa"]
clientes = hojas["clientes"]
vehiculos = hojas["vehiculos"]

st.title("🚗 Asistente de Inteligencia Artificial para Taller Automotriz")
st.caption("Sistema académico online basado en 14 semanas de operación.")

menu = st.sidebar.radio("Módulo", [
    "Dashboard", "Asistente IA", "Órdenes", "Técnicos",
    "Inventario", "Clientes y vehículos", "Predicción"
])

if menu == "Dashboard":
    total_fact = pd.to_numeric(fact["total"], errors="coerce").fillna(0).sum()
    retrasadas = int((ordenes["estado"].astype(str).str.lower()=="retrasado").sum())
    satisf = pd.to_numeric(seguimiento["satisfaccion_1_5"], errors="coerce").mean()

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Órdenes", len(ordenes))
    c2.metric("Facturación", moneda(total_fact))
    c3.metric("Retrasadas", retrasadas)
    c4.metric("Satisfacción", f"{satisf:.2f}/5")

    sem = ordenes.groupby("semana").size().reset_index(name="ordenes")
    st.plotly_chart(px.line(sem, x="semana", y="ordenes", markers=True,
                            title="Órdenes por semana"), use_container_width=True)

    estados = ordenes["estado"].value_counts().reset_index()
    estados.columns = ["estado","cantidad"]
    st.plotly_chart(px.pie(estados, names="estado", values="cantidad",
                           title="Estado de las órdenes"), use_container_width=True)

elif menu == "Asistente IA":
    st.subheader("🤖 Consulta inteligente")
    ejemplo = st.selectbox("Ejemplos", [
        "",
        "¿Cuál es la facturación total?",
        "¿Cuántas órdenes hubo en la semana 8?",
        "¿Cuántas órdenes están retrasadas?",
        "¿Cuál es el técnico más eficiente?",
        "¿Qué repuestos tienen stock crítico?",
        "¿Cuál es el servicio más solicitado?",
        "Dame recomendaciones para mejorar el taller"
    ])
    pregunta = st.text_input("Pregunta", value=ejemplo)
    if st.button("Consultar", type="primary") and pregunta:
        st.success(respuesta_ia(pregunta, ordenes, fact, control, repuestos, servicios, seguimiento))

elif menu == "Órdenes":
    semanas = sorted(ordenes["semana"].dropna().unique())
    seleccion = st.multiselect("Semanas", semanas, default=semanas)
    estados = st.multiselect("Estados", sorted(ordenes["estado"].dropna().unique()))
    f = ordenes[ordenes["semana"].isin(seleccion)]
    if estados:
        f = f[f["estado"].isin(estados)]
    st.dataframe(f, use_container_width=True, hide_index=True)

elif menu == "Técnicos":
    st.dataframe(control, use_container_width=True, hide_index=True)
    if "eficiencia" in control:
        tmp = control.copy()
        tmp["eficiencia"] = pd.to_numeric(tmp["eficiencia"], errors="coerce")
        graf = tmp.groupby("tecnico", as_index=False)["eficiencia"].mean()
        st.plotly_chart(px.bar(graf, x="tecnico", y="eficiencia",
                               title="Eficiencia promedio"), use_container_width=True)

elif menu == "Inventario":
    r = repuestos.copy()
    r["stock_actual"] = pd.to_numeric(r["stock_actual"], errors="coerce").fillna(0)
    r["stock_minimo"] = pd.to_numeric(r["stock_minimo"], errors="coerce").fillna(0)
    r["alerta"] = np.where(r["stock_actual"] <= r["stock_minimo"], "CRÍTICO", "NORMAL")
    st.dataframe(r, use_container_width=True, hide_index=True)
    st.plotly_chart(px.bar(r, x="repuesto", y="stock_actual", color="alerta",
                           title="Stock disponible"), use_container_width=True)

elif menu == "Clientes y vehículos":
    t1,t2 = st.tabs(["Clientes","Vehículos"])
    with t1:
        st.dataframe(clientes, use_container_width=True, hide_index=True)
    with t2:
        st.dataframe(vehiculos, use_container_width=True, hide_index=True)

elif menu == "Predicción":
    serie = ordenes.groupby("semana").size().reset_index(name="ordenes")
    model = LinearRegression().fit(serie[["semana"]], serie["ordenes"])
    futuras = np.arange(int(serie["semana"].max())+1, int(serie["semana"].max())+7)
    pred = np.maximum(0, np.round(model.predict(futuras.reshape(-1,1)))).astype(int)
    futuro = pd.DataFrame({"semana": futuras, "ordenes_pronosticadas": pred})
    st.dataframe(futuro, use_container_width=True, hide_index=True)
    st.plotly_chart(px.line(futuro, x="semana", y="ordenes_pronosticadas",
                            markers=True, title="Pronóstico de demanda"), use_container_width=True)
