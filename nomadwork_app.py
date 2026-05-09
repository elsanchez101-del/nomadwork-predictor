"""
NomadWork — Motor de Bloqueo Dinámico de Disponibilidad
App Streamlit: Dashboard interactivo del sistema predictivo
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches

# ─── Configuración de página ───────────────────────────────────────────────
st.set_page_config(
    page_title="NomadWork — Motor Predictivo",
    page_icon="🪑",
    layout="wide",
)

# ─── Estilos ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #F8F9FA; }
    .stApp { background-color: #F8F9FA; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        border: 1px solid #E5E7EB;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .metric-value { font-size: 2rem; font-weight: 700; margin: 4px 0; }
    .metric-label { font-size: 0.8rem; color: #6B7280; font-weight: 500; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-delta { font-size: 0.85rem; margin-top: 4px; }
    .tag-critico { background: #FEE2E2; color: #991B1B; padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; }
    .tag-abierto { background: #D1FAE5; color: #065F46; padding: 2px 10px; border-radius: 20px; font-size: 0.75rem; font-weight: 600; }
    .result-row {
        background: white;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 6px 0;
        border: 1px solid #E5E7EB;
        display: flex;
        align-items: center;
    }
    h1, h2, h3, h4, p { color: #111827 !important; }
    h1 { font-size: 1.6rem !important; }
    h2 { font-size: 1.1rem !important; font-weight: 600 !important; }
    .stSlider > div { padding: 0; }
    div[data-testid="stMetric"] {
        background: white;
        border-radius: 12px;
        padding: 16px 20px;
        border: 1px solid #E5E7EB;
    }
    div[data-testid="stMetric"] label { color: #6B7280 !important; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #111827 !important; font-weight: 700 !important; }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] svg { display: none !important; }
    .stMarkdown p, .stMarkdown span { color: #374151 !important; }
    .stExpander summary p { color: #111827 !important; font-weight: 600 !important; }
    .stCaption, [data-testid="stCaptionContainer"] p { color: #6B7280 !important; }
    [data-testid="stSidebar"] { background-color: #F1F5F9 !important; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] label, [data-testid="stSidebar"] span { color: #111827 !important; }
    .tag-critico { background: #FEE2E2 !important; color: #991B1B !important; padding: 3px 12px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }
    .tag-abierto { background: #D1FAE5 !important; color: #065F46 !important; padding: 3px 12px; border-radius: 20px; font-size: 0.8rem; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─── Constantes ────────────────────────────────────────────────────────────
PEAK_DAYS   = ['Friday', 'Saturday', 'Sunday']
DAYS_ES     = {'Friday': 'Viernes', 'Saturday': 'Sábado', 'Sunday': 'Domingo'}
HOUR_ORDER  = ['9:00','10:00','11:00','12:00','13:00','14:00',
               '15:00','16:00','17:00','18:00','19:00']


# ─── Funciones ─────────────────────────────────────────────────────────────
@st.cache_data
def cargar_datos(archivo):
    return pd.read_excel(archivo)


def calcular_cierre(df, cafe, day, umbral):
    subset = df[(df['Cafe_Name'] == cafe) & (df['DayOfWeek'] == day)]
    for hour in HOUR_ORDER:
        h_data = subset[subset['TimeOfDay'] == hour]
        if len(h_data) == 0:
            continue
        rate = (h_data['Booking_Status'] == 'FAILED_NO_SEAT').mean()
        if rate >= umbral:
            return hour, round(rate * 100, 1)
    return None, None


def generar_heatmap(df, cafe, umbral):
    day_order  = ['Friday', 'Saturday', 'Sunday']
    day_labels = ['Viernes', 'Sábado', 'Domingo']

    df_cafe = df[df['Cafe_Name'] == cafe] if cafe != 'Todos' else df
    df_cafe = df_cafe[df_cafe['DayOfWeek'].isin(day_order)]

    total  = df_cafe.groupby(['DayOfWeek','TimeOfDay']).size().unstack(fill_value=0).reindex(day_order).reindex(columns=HOUR_ORDER, fill_value=0)
    failed = df_cafe[df_cafe['Booking_Status']=='FAILED_NO_SEAT'].groupby(['DayOfWeek','TimeOfDay']).size().unstack(fill_value=0).reindex(day_order).reindex(columns=HOUR_ORDER, fill_value=0)
    pct    = (failed / total.replace(0, 1) * 100).round(0).astype(int)

    fig, ax = plt.subplots(figsize=(9, 2.8))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    cmap_normal   = mcolors.LinearSegmentedColormap.from_list('n', ['#F8F9FA','#FEE2E2','#FCA5A5'])
    cmap_critical = mcolors.LinearSegmentedColormap.from_list('c', ['#FCA5A5','#EF4444','#991B1B'])

    def es_critico(day, hour):
        h = int(hour.split(':')[0])
        if day in ['Saturday', 'Sunday']: return True
        if day == 'Friday' and h >= int(calcular_cierre(df, cafe if cafe != 'Todos' else 'Bean & Leaf', 'Friday', umbral)[0].split(':')[0] if calcular_cierre(df, cafe if cafe != 'Todos' else 'Bean & Leaf', 'Friday', umbral)[0] else 99): return True
        return False

    for i, day in enumerate(day_order):
        for j, hour in enumerate(HOUR_ORDER):
            val     = pct.loc[day, hour] if day in pct.index else 0
            critico = es_critico(day, hour)
            color     = cmap_critical(min(val/100, 1.0)) if critico else cmap_normal(min(val/30, 1.0))
            txt_color = ('white' if val > 40 else '#7F1D1D') if critico else '#9CA3AF'
            fw        = 'bold' if critico else 'normal'

            ax.add_patch(mpatches.FancyBboxPatch(
                (j+0.05, i+0.05), 0.9, 0.9,
                boxstyle="round,pad=0.02",
                facecolor=color, edgecolor='white', linewidth=1.5
            ))
            if val > 0:
                ax.text(j+0.5, i+0.5, f'{val}%', ha='center', va='center',
                        fontsize=10, color=txt_color, fontweight=fw)

    ax.set_xlim(0, len(HOUR_ORDER))
    ax.set_ylim(0, len(day_order))
    ax.set_xticks([i+0.5 for i in range(len(HOUR_ORDER))])
    ax.set_xticklabels(HOUR_ORDER, fontsize=8, color='#6B7280', rotation=45, ha='left')
    ax.set_yticks([i+0.5 for i in range(len(day_order))])
    ax.set_yticklabels(day_labels, fontsize=10, color='#374151', fontweight='bold')
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    plt.tight_layout(pad=0.3)
    return fig


# ─── Header ────────────────────────────────────────────────────────────────
st.markdown("## 🪑 NomadWork — Motor de Bloqueo Dinámico")
st.markdown("**Sistema predictivo de cierre de reservas por local y horario**")
st.divider()

# ─── Carga de datos ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuración")
    archivo = st.file_uploader("Subir archivo de reservas (.xlsx)", type=["xlsx"])
    umbral  = st.slider("Umbral de activación Modo Pico (%)", 10, 50, 25, 5,
                        help="% de FAILED_NO_SEAT a partir del cual se bloquean reservas") / 100
    st.markdown(f"**Umbral actual: {int(umbral*100)}%**")
    st.divider()
    st.markdown("### 📖 ¿Cómo funciona?")
    st.markdown("""
1. Sube el Excel de reservas
2. Ajusta el umbral de sensibilidad
3. El motor calcula automáticamente cuándo cerrar reservas por local
4. Los resultados se actualizan en tiempo real
    """)
    st.markdown("---")
    st.caption("Motor de Bloqueo Dinámico v1.0 · NomadWork 2026")

if archivo is None:
    st.info("👈 Sube el archivo **data-AReservasQ3.xlsx** en el panel izquierdo para comenzar.")
    st.stop()

df = cargar_datos(archivo)
cafes = sorted(df['Cafe_Name'].unique())

# ─── KPIs generales ────────────────────────────────────────────────────────
total_reservas = len(df)
failed_total   = (df['Booking_Status'] == 'FAILED_NO_SEAT').sum()
failed_pct     = round(failed_total / total_reservas * 100, 1)

def es_critico_row(row):
    h = int(row['TimeOfDay'].split(':')[0])
    if row['DayOfWeek'] in ['Saturday', 'Sunday']: return True
    if row['DayOfWeek'] == 'Friday' and h >= 15: return True
    return False

df['en_pico'] = df.apply(es_critico_row, axis=1)
failed_pico   = df[df['en_pico'] & (df['Booking_Status'] == 'FAILED_NO_SEAT')]
pct_en_pico   = round(len(failed_pico) / failed_total * 100, 1)
reservas_salvas = df[df['en_pico']].shape[0]

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total reservas", f"{total_reservas:,}", "Q3 2025")
with col2:
    st.metric("Tasa de fallo global", f"{failed_pct}%", f"{failed_total} reservas FAILED", delta_color="inverse")
with col3:
    st.metric("Fallos en horas pico", f"{pct_en_pico}%", "del total de FAILED")
with col4:
    st.metric("Reservas en horas pico", f"{reservas_salvas:,}", f"{round(reservas_salvas/total_reservas*100,1)}% del total")

st.divider()

# ─── Resultados por local ──────────────────────────────────────────────────
st.markdown("### 📍 Recomendaciones de cierre por local")
st.caption(f"El sistema bloquea reservas cuando la tasa de FAILED supera el **{int(umbral*100)}%** en esa franja horaria")

for cafe in cafes:
    with st.expander(f"**{cafe}**", expanded=True):
        cols = st.columns(3)
        for idx, (day, day_es) in enumerate(DAYS_ES.items()):
            hora, tasa = calcular_cierre(df, cafe, day, umbral)
            with cols[idx]:
                if hora:
                    st.markdown(f"**{day_es}**")
                    st.markdown(f"<span class='tag-critico'>🔴 Cerrar desde {hora}</span>", unsafe_allow_html=True)
                    st.caption(f"{tasa}% FAILED al activarse")
                else:
                    st.markdown(f"**{day_es}**")
                    st.markdown(f"<span class='tag-abierto'>🟢 Reservas abiertas</span>", unsafe_allow_html=True)
                    st.caption("Sin umbral alcanzado")

st.divider()

# ─── Heatmap ──────────────────────────────────────────────────────────────
st.markdown("### 🗓️ Heatmap de fallos — Fin de semana")
cafe_sel = st.selectbox("Seleccionar local", cafes)

fig = generar_heatmap(df, cafe_sel, umbral)
st.pyplot(fig, use_container_width=True)

st.divider()

# ─── Tabla resumen exportable ─────────────────────────────────────────────
st.markdown("### 📊 Tabla resumen — Exportar")
filas = []
for cafe in cafes:
    for day, day_es in DAYS_ES.items():
        hora, tasa = calcular_cierre(df, cafe, day, umbral)
        filas.append({
            'Local':           cafe,
            'Día':             day_es,
            'Hora de cierre':  hora if hora else 'Sin bloqueo',
            'FAILED % al cierre': f"{tasa}%" if tasa else '< umbral',
            'Modo Pico':       '🔴 Activo' if hora else '🟢 Inactivo',
            'Umbral aplicado': f"{int(umbral*100)}%"
        })

df_res = pd.DataFrame(filas)
st.dataframe(df_res, use_container_width=True, hide_index=True)

csv = df_res.to_csv(index=False).encode('utf-8')
st.download_button(
    label="⬇️ Descargar resultados CSV",
    data=csv,
    file_name=f"nomadwork_bloqueo_umbral{int(umbral*100)}.csv",
    mime="text/csv"
)

st.divider()
st.caption("NomadWork · Motor de Bloqueo Dinámico de Disponibilidad · Startup Challenge CEUP 2026")
