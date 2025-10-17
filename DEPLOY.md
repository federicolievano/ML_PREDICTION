# 🚀 Deploy Instructions - Streamlit Cloud

## 📋 Prerequisites

1. **GitHub Account** - Necesitas una cuenta en GitHub
2. **Streamlit Cloud Account** - Conecta tu GitHub a Streamlit Cloud
3. **Modelos Entrenados** - Los modelos deben estar en el repositorio

## 🔧 Setup Steps

### 1. Subir a GitHub
```bash
# Inicializar repositorio
git init
git add .
git commit -m "Initial commit: ML Regression App"

# Conectar con GitHub (reemplaza con tu repositorio)
git remote add origin https://github.com/TU_USUARIO/TU_REPOSITORIO.git
git branch -M main
git push -u origin main
```

### 2. Deploy en Streamlit Cloud
1. Ve a [share.streamlit.io](https://share.streamlit.io)
2. Conecta tu cuenta de GitHub
3. Selecciona tu repositorio
4. Configura:
   - **Main file path**: `streamlit_app.py`
   - **Python version**: 3.8+
5. Click "Deploy"

## 📁 Estructura Requerida

```
TU_REPOSITORIO/
├── streamlit_app.py          # App principal
├── requirements.txt          # Dependencias
├── src/                      # Módulos
│   ├── data_loader.py
│   ├── models_simple.py
│   └── predictor.py
├── models/                   # Modelos entrenados
│   ├── *.pkl
│   └── scaler.pkl
├── training_data.csv         # Datos de entrenamiento
├── blind_test_data.csv       # Datos de prueba
└── README.md
```

## ⚠️ Notas Importantes

- **Los modelos deben estar entrenados** antes del deploy
- **Los archivos .pkl deben estar en el repositorio**
- **Streamlit Cloud ejecutará automáticamente** `pip install -r requirements.txt`
- **La app se actualizará automáticamente** cuando hagas push a GitHub

## 🎯 URL Final

Tu app estará disponible en:
`https://TU_USUARIO-TU_REPOSITORIO-streamlit-app-XXXXXX.streamlit.app`

