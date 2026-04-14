"""
Motor Control Dashboard
Real-time DC/AC motor speed control with PID tuning.

Author: Wassim BELAID
Run: streamlit run dashboard/app.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from streamlit_autorefresh import st_autorefresh
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from models.motor import (
    DCMotorSimulator, DCMotorParams,
    ACMotorSimulator, ACMotorParams,
    MotorPIDController,
)

st.set_page_config(page_title="🔧 Motor Control", page_icon="🔧", layout="wide")
st_autorefresh(interval=500, key="motor_refresh")

st.markdown("""
<style>
.main{background:#0e1117;}
.param-box{background:#1a1d2e;border-radius:10px;padding:16px;border:1px solid #2a2d3e;}
.gauge-label{color:#aaa;font-size:12px;margin:0;}
</style>""", unsafe_allow_html=True)

# ── Session init ──────────────────────────────────────────────────────────────
if "motor_type" not in st.session_state:
    st.session_state.motor_type = "DC"
    st.session_state.dc_motor = DCMotorSimulator(DCMotorParams())
    st.session_state.ac_motor = ACMotorSimulator(ACMotorParams())
    st.session_state.pid = MotorPIDController(kp=15.0, ki=80.0, kd=0.02,
                                               setpoint=150.0, output_min=-220, output_max=220)
    st.session_state.running = False
    st.session_state.steps_per_tick = 20
    st.session_state.dt = 0.001
    st.session_state.t_total = 0.0

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔧 Motor Control PID")
    st.divider()

    motor_type = st.selectbox("Motor type", ["DC Motor", "AC Induction Motor"])
    st.session_state.motor_type = motor_type.split()[0]

    st.divider()
    st.subheader("🎯 Speed Setpoint")

    if st.session_state.motor_type == "DC":
        sp_rpm = st.slider("Setpoint (RPM)", 0, 2000, 1432)
        sp_rad = sp_rpm * 2 * np.pi / 60
        st.session_state.pid.set_setpoint(sp_rad)
        st.session_state.pid.out_min = -220
        st.session_state.pid.out_max = 220
    else:
        sp_pct = st.slider("Speed (%)", 0, 110, 100)
        ac = st.session_state.ac_motor
        st.session_state.pid.set_setpoint(ac.p.omega_nom * sp_pct / 100)
        st.session_state.pid.out_min = 0.0
        st.session_state.pid.out_max = 1.3

    st.divider()
    st.subheader("⚙️ PID Tuning")
    kp = st.slider("Kp (Proportional)", 0.1, 50.0, 15.0, 0.1)
    ki = st.slider("Ki (Integral)", 0.0, 200.0, 80.0, 1.0)
    kd = st.slider("Kd (Derivative)", 0.0, 1.0, 0.02, 0.001)
    st.session_state.pid.kp = kp
    st.session_state.pid.ki = ki
    st.session_state.pid.kd = kd

    st.divider()
    st.subheader("🏋️ Load")
    if st.session_state.motor_type == "DC":
        t_load = st.slider("Load torque (N·m)", 0.0, 10.0, 2.0, 0.1)
        st.session_state.dc_motor.set_load_torque(t_load)
    else:
        t_load_ac = st.slider("Load torque (N·m)", 0.0, 100.0, 40.0, 1.0)
        st.session_state.ac_motor.set_load_torque(t_load_ac)

    st.divider()
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        if st.button("▶ START" if not st.session_state.running else "⏸ PAUSE",
                     use_container_width=True, type="primary"):
            st.session_state.running = not st.session_state.running
    with col_b2:
        if st.button("🔄 RESET", use_container_width=True):
            st.session_state.dc_motor.reset()
            st.session_state.ac_motor.reset()
            st.session_state.pid.reset()
            st.session_state.t_total = 0.0
            st.session_state.running = False

# ── Run simulation ────────────────────────────────────────────────────────────
if st.session_state.running:
    dt = st.session_state.dt
    steps = st.session_state.steps_per_tick

    if st.session_state.motor_type == "DC":
        motor = st.session_state.dc_motor
        pid = st.session_state.pid
        for _ in range(steps):
            Va = pid.compute(motor.omega, dt)
            motor.step(Va, dt)
        st.session_state.t_total += steps * dt
    else:
        motor = st.session_state.ac_motor
        pid = st.session_state.pid
        for _ in range(steps):
            V_pu = pid.compute(motor.omega, dt)
            motor.step(V_pu, dt)
        st.session_state.t_total += steps * dt

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown(f"## 🔧 Motor Speed Control — {motor_type}")
st.caption(f"PID closed-loop control | t = {st.session_state.t_total:.2f}s | {'▶ RUNNING' if st.session_state.running else '⏸ PAUSED'}")

# ── REAL-TIME GAUGES ──────────────────────────────────────────────────────────
if st.session_state.motor_type == "DC":
    motor = st.session_state.dc_motor
    speed_rpm = motor.speed_rpm
    speed_nom = motor.p.omega_nom * 60 / (2*np.pi)
    sp_rpm_disp = st.session_state.pid.setpoint * 60 / (2*np.pi)
    torque = motor.torque
    current = motor.ia
    voltage = motor.Va
    eff = motor.efficiency
    error_pct = (st.session_state.pid.setpoint - motor.omega) / max(st.session_state.pid.setpoint, 1) * 100
else:
    motor = st.session_state.ac_motor
    speed_rpm = motor.speed_rpm
    speed_nom = motor.p.omega_nom * 60 / (2*np.pi)
    sp_rpm_disp = st.session_state.pid.setpoint * 60 / (2*np.pi)
    torque = motor.T_em
    current = torque / max(motor.p.Kt if hasattr(motor.p, 'Kt') else 1.0, 0.001)
    voltage = st.session_state.pid.output * motor.p.V_nom
    eff = motor.p.eta * 100 * (1 - abs(motor.slip))
    error_pct = (st.session_state.pid.setpoint - motor.omega) / max(st.session_state.pid.setpoint, 1) * 100

g1, g2, g3, g4 = st.columns(4)

# Speed gauge
with g1:
    fig_spd = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=speed_rpm,
        delta={"reference": sp_rpm_disp, "suffix": " RPM"},
        gauge={
            "axis": {"range": [0, speed_nom * 1.2]},
            "bar": {"color": "#2196F3"},
            "steps": [
                {"range": [0, speed_nom * 0.8], "color": "#1a1d2e"},
                {"range": [speed_nom * 0.8, speed_nom * 1.1], "color": "#003d1a"},
                {"range": [speed_nom * 1.1, speed_nom * 1.2], "color": "#3d0000"},
            ],
            "threshold": {"line": {"color": "white", "width": 2}, "value": sp_rpm_disp},
        },
        number={"suffix": " RPM", "font": {"color": "#2196F3"}},
        title={"text": "Speed", "font": {"color": "#aaa"}},
    ))
    fig_spd.update_layout(template="plotly_dark", height=200, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig_spd, use_container_width=True)

with g2:
    t_max = 50 if st.session_state.motor_type == "DC" else 200
    fig_tq = go.Figure(go.Indicator(
        mode="gauge+number",
        value=abs(torque),
        gauge={"axis": {"range": [0, t_max]}, "bar": {"color": "#FF9800"}},
        number={"suffix": " N·m", "font": {"color": "#FF9800"}},
        title={"text": "Torque", "font": {"color": "#aaa"}},
    ))
    fig_tq.update_layout(template="plotly_dark", height=200, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig_tq, use_container_width=True)

with g3:
    fig_err = go.Figure(go.Indicator(
        mode="gauge+number",
        value=abs(error_pct),
        gauge={
            "axis": {"range": [0, 20]},
            "bar": {"color": "#ff3333" if abs(error_pct) > 5 else "#00cc66"},
            "steps": [{"range": [0, 5], "color": "#003d1a"}, {"range": [5, 20], "color": "#3d0000"}],
        },
        number={"suffix": "%", "font": {"color": "#ff3333" if abs(error_pct) > 5 else "#00cc66"}},
        title={"text": "Speed Error", "font": {"color": "#aaa"}},
    ))
    fig_err.update_layout(template="plotly_dark", height=200, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig_err, use_container_width=True)

with g4:
    fig_eff = go.Figure(go.Indicator(
        mode="gauge+number",
        value=eff,
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#9C27B0"},
            "steps": [{"range": [0, 70], "color":"#3d0000"}, {"range":[70,90],"color":"#3d2200"}, {"range":[90,100],"color":"#003d1a"}],
        },
        number={"suffix": "%", "font": {"color": "#9C27B0"}},
        title={"text": "Efficiency", "font": {"color": "#aaa"}},
    ))
    fig_eff.update_layout(template="plotly_dark", height=200, margin=dict(l=10,r=10,t=30,b=10))
    st.plotly_chart(fig_eff, use_container_width=True)

st.divider()

# ── TREND CHARTS ──────────────────────────────────────────────────────────────
col_l, col_r = st.columns([2, 1])

with col_l:
    if st.session_state.motor_type == "DC":
        hist = st.session_state.dc_motor.history
    else:
        hist = st.session_state.ac_motor.history

    pid_hist = st.session_state.pid.history

    tab1, tab2 = st.tabs(["📈 Speed Response", "🔧 PID Signals"])

    with tab1:
        if hist["t"]:
            fig_resp = make_subplots(rows=2, cols=1, shared_xaxes=True,
                subplot_titles=["Speed (RPM)", "Control Output"],
                vertical_spacing=0.12)

            rpm_hist = [w * 60 / (2*np.pi) for w in hist["omega"]]
            sp_line = [sp_rpm_disp] * len(hist["t"])

            fig_resp.add_trace(go.Scatter(x=hist["t"], y=rpm_hist, mode="lines",
                line=dict(color="#2196F3", width=2), name="Speed (RPM)"), row=1, col=1)
            fig_resp.add_trace(go.Scatter(x=hist["t"], y=sp_line, mode="lines",
                line=dict(color="white", width=1, dash="dash"), name="Setpoint"), row=1, col=1)

            if pid_hist:
                pid_t = [h["t"] for h in pid_hist]
                pid_out = [h["output"] for h in pid_hist]
                fig_resp.add_trace(go.Scatter(x=pid_t, y=pid_out, mode="lines",
                    line=dict(color="#FF9800", width=1.5), name="Output"), row=2, col=1)

            fig_resp.update_layout(template="plotly_dark", height=380,
                margin=dict(l=0,r=0,t=30,b=0))
            st.plotly_chart(fig_resp, use_container_width=True)

    with tab2:
        if pid_hist:
            pid_t = [h["t"] for h in pid_hist]
            fig_pid = go.Figure()
            fig_pid.add_trace(go.Scatter(x=pid_t, y=[h["p"] for h in pid_hist],
                line=dict(color="#cc0000"), name="P term"))
            fig_pid.add_trace(go.Scatter(x=pid_t, y=[h["i"] for h in pid_hist],
                line=dict(color="#2196F3"), name="I term"))
            fig_pid.add_trace(go.Scatter(x=pid_t, y=[h["d"] for h in pid_hist],
                line=dict(color="#9C27B0"), name="D term"))
            fig_pid.add_trace(go.Scatter(x=pid_t, y=[h["output"] for h in pid_hist],
                line=dict(color="white", width=2), name="Total output"))
            fig_pid.update_layout(template="plotly_dark", height=380,
                margin=dict(l=0,r=0,t=10,b=0))
            st.plotly_chart(fig_pid, use_container_width=True)

with col_r:
    st.subheader("📋 Motor Parameters")
    if st.session_state.motor_type == "DC":
        p = st.session_state.dc_motor.p
        params_data = [
            ("Ra (Ω)", p.Ra), ("La (H)", p.La),
            ("Ke (V·s/rad)", p.Ke), ("Kt (N·m/A)", p.Kt),
            ("J (kg·m²)", p.J), ("B (N·m·s/rad)", p.B),
            ("Vnom (V)", p.V_nom), ("Inom (A)", p.I_nom),
            ("ωnom (rad/s)", p.omega_nom),
        ]
    else:
        p = st.session_state.ac_motor.p
        params_data = [
            ("Poles", p.P), ("Freq (Hz)", p.f),
            ("Vnom (V)", p.V_nom), ("Pnom (kW)", p.P_nom/1000),
            ("η (%)", p.eta*100), ("cos φ", p.cos_phi),
            ("slip nom", p.s_nom), ("J (kg·m²)", p.J),
            ("ωsync (rad/s)", round(p.omega_sync, 1)),
        ]

    params_df = pd.DataFrame(params_data, columns=["Parameter", "Value"])
    st.dataframe(params_df, use_container_width=True, hide_index=True)

    st.subheader("⚙️ PID Status")
    pid = st.session_state.pid
    st.markdown(f"""
    <div class="param-box">
        <p style="margin:4px 0">Kp = <b style="color:white">{pid.kp}</b></p>
        <p style="margin:4px 0">Ki = <b style="color:white">{pid.ki}</b></p>
        <p style="margin:4px 0">Kd = <b style="color:white">{pid.kd}</b></p>
        <p style="margin:4px 0">Setpoint = <b style="color:white">{pid.setpoint:.1f} rad/s</b></p>
        <p style="margin:4px 0">Output = <b style="color:#FF9800">{pid.output:.2f}</b></p>
        <p style="margin:4px 0">Error = <b style="color:{'#ff3333' if abs(pid.error)>5 else '#00cc66'}">{pid.error:.3f}</b></p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("💡 PID Tuning Guide")
    st.markdown("""
    | Parameter | Effect |
    |-----------|--------|
    | ↑ **Kp** | Faster response, may oscillate |
    | ↑ **Ki** | Eliminates steady-state error |
    | ↑ **Kd** | Reduces overshoot |

    **Ziegler-Nichols starting point:**
    - Set Ki=0, Kd=0
    - Increase Kp until oscillation
    - That Kp = Ku (ultimate gain)
    """)
