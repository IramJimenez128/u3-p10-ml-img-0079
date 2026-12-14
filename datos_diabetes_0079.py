import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
# Iram Jimenez NC = 0079

os.makedirs("datos-0079", exist_ok=True)

# Ejercicio No 31: Detección temprana de diabetes tipo 2
datos_diabetes = {
    "Paciente_ID": [f"PAC-{i:03d}" for i in range(1, 13)],
    "Glucosa_Ayunas": [85, 90, 165, 180, 88, 82, 92, 86, 170, 190, 158, 175],
    "Indice_Masa_Corporal": [22.5, 23.0, 33.5, 35.0, 22.0, 21.8, 23.5, 22.8, 34.0, 36.2, 32.8, 34.5],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1],  # 0=Sano, 1=Riesgo Diabetes, -1=Sin etiquetar
}

df_diabetes = pd.DataFrame(datos_diabetes)
df_diabetes.to_csv("datos-0079/diabetes-0079.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(
    df_diabetes["Etiqueta"]
    .value_counts()
    .rename({-1: "Sin Etiquetar (-1)", 0: "Sano (0)", 1: "Riesgo Diabetes (1)"})
)
X = df_diabetes[["Glucosa_Ayunas", "Indice_Masa_Corporal"]]
y_semi = df_diabetes["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df_diabetes["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df_diabetes["Estado_Final"] = df_diabetes["Prediccion_Final"].map({
    0: "Sano",
    1: "RIESGO DIABETES"
})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df_diabetes["Estado_Final"].value_counts())
print("\nPacientes sin etiquetar clasificados con riesgo de diabetes:")
print(df_diabetes[(df_diabetes["Etiqueta"] == -1) & (df_diabetes["Prediccion_Final"] == 1)])
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que se sabía al principio
sns.scatterplot(
    data=df_diabetes,
    x="Glucosa_Ayunas",
    y="Indice_Masa_Corporal",
    hue="Etiqueta",
    palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=110,
    ax=axes[0],
)
axes[0].set_title("1. Datos Iniciales (Sin Etiquetar en Gris) Iram Jimenez NC = 0079")
axes[0].set_xlabel("Glucosa en Ayunas (mg/dL)")
axes[0].set_ylabel("Índice de Masa Corporal (IMC)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df_diabetes,
    x="Glucosa_Ayunas",
    y="Indice_Masa_Corporal",
    hue="Estado_Final",
    palette={"Sano": "dodgerblue", "RIESGO DIABETES": "crimson"},
    s=110,
    ax=axes[1],
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas) Iram Jimenez NC = 0079")
axes[1].set_xlabel("Glucosa en Ayunas (mg/dL)")
axes[1].set_ylabel("Índice de Masa Corporal (IMC)")

plt.tight_layout()
plt.show()
print("Iram Jimenez NC = 0079")
