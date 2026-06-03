import streamlit as st

# Инициализация конфигурации приложения (должна быть строго первой в коде)
st.set_page_config(page_title="Workers Compensation ML", layout="wide")

# Настройка многостраничной навигации через st.Page
page_1 = st.Page("analysis_and_model.py", title="Анализ и модель", icon="📊")
page_2 = st.Page("presentation.py", title="Презентация проекта", icon="👨‍💻")

# Запуск бокового меню
current_page = st.navigation([page_1, page_2], position="sidebar", expanded=True)
current_page.run()
