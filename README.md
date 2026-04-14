# 🔧 Motor Control PID

Real-time DC and AC motor speed control with PID/PI regulator simulation.

## Features
- DC motor state-space simulation (armature current + speed)
- AC induction motor simplified model
- PID controller with anti-windup (back-calculation)
- Real-time tuning dashboard (Kp, Ki, Kd sliders)
- Step response visualization
- PID signal decomposition (P + I + D terms)

## Run
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Motor Models
- **DC Motor**: Ra, La, Ke, Kt, J, B parameters
- **AC Motor**: Linearized torque-slip characteristic
- **PID**: Discrete implementation with derivative on measurement

**Author:** Wassim BELAID — MSc Electrical Engineering, HES-SO Lausanne
