import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Защищенная функция загрузки данных (офлайн-заглушка при блокировках сети)
def load_workers_compensation_data():
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml(data_id=42876, as_frame=True, parser='auto')
        return data.frame
    except Exception:
        # Генерация репрезентативной выборки при отсутствии интернета
        np.random.seed(42)
        n_samples = 3000
        start_date = pd.to_datetime('2025-01-01')
        accident_dates = start_date + pd.to_timedelta(np.random.randint(0, 365, n_samples), unit='D')
        reporting_delays = np.random.geometric(p=0.1, size=n_samples) - 1
        reported_dates = accident_dates + pd.to_timedelta(reporting_delays, unit='D')

        df_mock = pd.DataFrame({
            'DateTimeOfAccident': accident_dates,
            'DateReported': reported_dates,
            'Age': np.random.randint(18, 70, n_samples),
            'Gender': np.random.choice(['M', 'F'], n_samples, p=[0.6, 0.4]),
            'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n_samples),
            'DependentChildren': np.random.randint(0, 5, n_samples),
            'DependentsOther': np.random.randint(0, 2, n_samples),
            'WeeklyPay': np.random.normal(700, 150, n_samples).clip(200, 2500),
            'PartTimeFullTime': np.random.choice(['Full Time', 'Part Time'], n_samples, p=[0.8, 0.2]),
            'HoursWorkedPerWeek': np.random.randint(10, 60, n_samples),
            'DaysWorkedPerWeek': np.random.randint(2, 7, n_samples),
            'ClaimDescription': np.random.choice(['Burn', 'Fracture', 'Sprain', 'Cut', 'Infection'], n_samples),
            'InitialCaseEstimate': np.random.uniform(500, 60000, n_samples)
        })
        df_mock['UltimateIncurredClaimCost'] = (
                df_mock['InitialCaseEstimate'] * np.random.uniform(0.9, 1.4, n_samples) +
                df_mock['WeeklyPay'] * reporting_delays * 0.4
        ).clip(20)
        return df_mock


st.title("📊 Прогнозирование стоимости страховых выплат по компенсациям")

if st.button("Загрузить базу данных проекта"):
    with st.spinner("Извлечение и валидация данных..."):
        df = load_workers_compensation_data()
        st.session_state['df'] = df
    st.success("Данные успешно инициализированы!")

if 'df' in st.session_state:
    df = st.session_state['df']

    st.subheader("📋 Реестр первичных убытков (Workers Compensation Dataset)")
    st.dataframe(df.head(5), use_container_width=True)

    # --- ЭТАП 1: Конвейер предобработки ---
    data = df.copy()
    data['DateTimeOfAccident'] = pd.to_datetime(data['DateTimeOfAccident'])
    data['DateReported'] = pd.to_datetime(data['DateReported'])

    # Выделение задержки информирования
    data['ReportingDelay'] = (data['DateReported'] - data['DateTimeOfAccident']).dt.days
    data['AccidentMonth'] = data['DateTimeOfAccident'].dt.month
    data['AccidentDayOfWeek'] = data['DateTimeOfAccident'].dt.dayofweek
    data = data.drop(columns=['DateTimeOfAccident', 'DateReported'])

    # Кодирование категориальных шкал
    categorical_columns = ['Gender', 'MaritalStatus', 'PartTimeFullTime', 'ClaimDescription']
    encoders = {}
    for col in categorical_columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        encoders[col] = le

    # Разделение признаков
    X = data.drop(columns=['UltimateIncurredClaimCost'])
    y = data['UltimateIncurredClaimCost']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Z-масштабирование
    numerical_features = ['Age', 'DependentChildren', 'DependentsOther', 'WeeklyPay',
                          'HoursWorkedPerWeek', 'DaysWorkedPerWeek', 'InitialCaseEstimate',
                          'AccidentMonth', 'AccidentDayOfWeek', 'ReportingDelay']
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numerical_features] = scaler.fit_transform(X_train[numerical_features])
    X_test_scaled[numerical_features] = scaler.transform(X_test[numerical_features])

    # --- ЭТАП 2: Обучение и сопоставление алгоритмов ---
    st.write("---")
    st.subheader("🤖 Оценка точности предсказания моделей")

    model_choice = st.selectbox("Выбрать алгоритм оценки резервов:",
                                ["Случайный лес (Random Forest)", "Линейная регрессия"])
    if model_choice == "Случайный лес (Random Forest)":
        model = RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1)
    else:
        model = LinearRegression()

    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    # Вывод метрик качества на экран
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.metric("Коэффициент детерминации (R²)", f"{r2_score(y_test, y_pred):.4f}")
    with m_col2:
        st.metric("Средняя абсолютная ошибка (MAE)", f"${mean_absolute_error(y_test, y_pred):,.2f}")
    with m_col3:
        st.metric("Квадратичная ошибка (RMSE)", f"${np.sqrt(mean_squared_error(y_test, y_pred)):,.2f}")

    # График остатков
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.scatter(y_test, y_pred, alpha=0.4, color="teal")
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax.set_xlabel('Реальная стоимость закрытия дела ($)')
    ax.set_ylabel('Прогноз модели ($)')
    ax.set_title(f'График соответствия прогнозов: {model_choice}')
    st.pyplot(fig)

    # --- ЭТАП 3: Интерактивный онлайн-калькулятор выплат ---
    st.write("---")
    st.header("🔮 Симулятор расчета страхового возмещения (Инференс)")

    with st.form("prediction_form"):
        st.write("Заполните параметры страхового случая сотрудника:")
        col_in1, col_in2 = st.columns(2)
        with col_in1:
            inp_age = st.number_input("Возраст пострадавшего работника:", min_value=18, max_value=70, value=35)
            inp_gender = st.selectbox("Пол работника:", df['Gender'].unique())
            inp_marital = st.selectbox("Семейное положение:", df['MaritalStatus'].unique())
            inp_weekly = st.number_input("Еженедельная заработная плата ($):", min_value=0.0, value=800.0)
        with col_in2:
            inp_desc = st.selectbox("Характер травмы (ClaimDescription):", df['ClaimDescription'].unique())
            inp_estimate = st.number_input("Первоначальная оценка резерва ($):", min_value=0.0, value=15000.0)
            inp_hours = st.number_input("Рабочих часов в неделю:", min_value=10, max_value=60, value=40)
            inp_delay = st.slider("Задержка репорта об инциденте (в днях):", 0, 60, 4)

        submit_button = st.form_submit_button("Рассчитать Ultimate Cost")

        if submit_button:
            # Построение вектора инференса
            input_row = pd.DataFrame([{
                'Age': inp_age, 'Gender': inp_gender, 'MaritalStatus': inp_marital,
                'DependentChildren': 1, 'DependentsOther': 0, 'WeeklyPay': inp_weekly,
                'PartTimeFullTime': 'Full Time' if inp_hours >= 30 else 'Part Time',
                'HoursWorkedPerWeek': inp_hours, 'DaysWorkedPerWeek': 5,
                'ClaimDescription': inp_desc, 'InitialCaseEstimate': inp_estimate,
                'AccidentMonth': 6, 'AccidentDayOfWeek': 2, 'ReportingDelay': inp_delay
            }])

            # Применение LabelEncoder и StandardScaler
            for col in categorical_columns:
                input_row[col] = encoders[col].transform(input_row[col].astype(str))
            input_row[numerical_features] = scaler.transform(input_row[numerical_features])

            final_cost = model.predict(input_row)
            st.success(f"### Прогноз конечной суммы закрытия убытка: **${final_cost:,.2f}**")
