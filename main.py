import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


df = pd.read_csv("student_data.csv")

print("Veri Setinin İlk 5 Satırı:")
print(df.head())

X = df[["study_hours", "sleep_hours", "attendance", "previous_grade"]]
y = df["final_grade"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performansı:")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

results = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred
})

print("\nGerçek ve Tahmin Edilen Notlar:")
print(results)

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Final Grade")
plt.ylabel("Predicted Final Grade")
plt.title("Actual vs Predicted Grades")
plt.show()

new_data = pd.DataFrame({
    "study_hours": [6],
    "sleep_hours": [7],
    "attendance": [90],
    "previous_grade": [75]
})

prediction = model.predict(new_data)
print("\nYeni öğrenci için tahmini final notu:", round(prediction[0], 2))

print("\nKorelasyon Matrisi:")
print(df.corr())

plt.figure(figsize=(8, 6))
plt.imshow(df.corr(), cmap="Blues", interpolation="nearest")
plt.colorbar()
plt.xticks(range(len(df.columns)), df.columns, rotation=45)
plt.yticks(range(len(df.columns)), df.columns)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

study = float(input("Study hours: "))
sleep = float(input("Sleep hours: "))
attendance = float(input("Attendance: "))
previous = float(input("Previous grade: "))

user_data = pd.DataFrame({
    "study_hours": [study],
    "sleep_hours": [sleep],
    "attendance": [attendance],
    "previous_grade": [previous]
})

pred = model.predict(user_data)
print("Tahmini final notu:", round(pred[0], 2))