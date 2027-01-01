
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

PROJECT_DIR = Path(r"C:\Users\sam\Documents\DataMining\DM project")

MODEL_PATH = PROJECT_DIR / "Models" / "final_ridge_regression_pipeline.pkl"
RESULTS_DIR = PROJECT_DIR / "Results"

st.set_page_config(
    page_title="Student Academic Achievement Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==========================================================
# 2. LOAD MODEL
# ==========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
    feature_names = list(model.feature_names_in_)
    preprocessor = model.named_steps["preprocessor"]

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# ==========================================================
# 3. CATEGORICAL FEATURES
# ==========================================================

try:

    cat_transformer = preprocessor.named_transformers_["cat"]
    encoder = cat_transformer.named_steps["encoder"]

    cat_columns = list(
        next(
            transformer[2]
            for transformer in preprocessor.transformers_
            if transformer[0] == "cat"
        )
    )

    category_options = {
        column: [
            str(value)
            for value in categories
            if pd.notna(value)
        ]
        for column, categories in zip(
            cat_columns,
            encoder.categories_
        )
    }

except Exception as error:
    st.error(f"Feature configuration error: {error}")
    st.stop()


def get_category_options(column):
    return category_options.get(column, ["Not specified"])


# ==========================================================
# 4. PROFESSIONAL DATA SCIENCE DESIGN
# ==========================================================

st.markdown("""
<style>

/* ==========================================
   MAIN BACKGROUND
========================================== */

.stApp {
    background-color: #061426;
    background-image:
        radial-gradient(
            circle at 10% 75%,
            rgba(0, 170, 255, 0.18),
            transparent 25%
        ),
        radial-gradient(
            circle at 90% 15%,
            rgba(0, 110, 220, 0.18),
            transparent 25%
        ),
        radial-gradient(
            circle at 50% 45%,
            rgba(0, 90, 150, 0.08),
            transparent 45%
        );

    color: #f0f6ff;
}

/* ==========================================
   DATA SCIENCE DOT PATTERN
========================================== */

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.22;

    background-image:
        radial-gradient(
            circle,
            #36caff 2px,
            transparent 3px
        );

    background-size: 115px 105px;
}

/* ==========================================
   GRID AND DATA NETWORK EFFECT
========================================== */

.stApp::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: 0.10;

    background-image:
        linear-gradient(
            rgba(65, 175, 255, 0.3) 1px,
            transparent 1px
        ),
        linear-gradient(
            90deg,
            rgba(65, 175, 255, 0.3) 1px,
            transparent 1px
        );

    background-size: 55px 55px;
}

/* ==========================================
   MAIN CONTENT
========================================== */

.main .block-container {

    position: relative;
    z-index: 1;

    max-width: 1350px;

    padding-top: 2rem;
    padding-bottom: 125px;
}

/* Hide sidebar */

[data-testid="stSidebar"] {
    display: none;
}

/* ==========================================
   HERO SECTION
========================================== */

.hero {

    position: relative;
    overflow: hidden;

    background:
        radial-gradient(
            circle at 80% 20%,
            rgba(0, 180, 255, 0.13),
            transparent 25%
        ),
        linear-gradient(
            135deg,
            #112b48,
            #09182b 70%
        );

    border: 1px solid #315d7e;

    border-radius: 24px;

    padding: 90px 30px;

    text-align: center;

    max-width: 1100px;

    margin: 10px auto 40px auto;

    box-shadow:
        0 15px 50px rgba(0, 0, 0, 0.25),
        0 0 30px rgba(0, 153, 255, 0.10);
}

/* Decorative data points */

.hero::before {

    content: "";

    position: absolute;

    inset: 0;

    pointer-events: none;

    background-image:

        radial-gradient(
            circle at 12% 20%,
            #36caff 3px,
            transparent 4px
        ),

        radial-gradient(
            circle at 25% 75%,
            #36caff 3px,
            transparent 4px
        ),

        radial-gradient(
            circle at 75% 25%,
            #36caff 3px,
            transparent 4px
        ),

        radial-gradient(
            circle at 88% 70%,
            #36caff 3px,
            transparent 4px
        ),

        radial-gradient(
            circle at 95% 15%,
            #ff9f43 5px,
            transparent 6px
        ),

        linear-gradient(
            25deg,
            transparent 48%,
            rgba(60, 180, 255, 0.12) 49%,
            transparent 50%
        );

}

/* Hero content */

.hero-content {

    position: relative;
    z-index: 2;
}

.hero-icon {

    font-size: 70px;

    margin-bottom: 25px;

    filter:
        drop-shadow(
            0 0 15px rgba(0, 180, 255, 0.35)
        );
}

.hero h1 {

    color: #ffffff;

    font-size: 40px;

    font-weight: 800;

    line-height: 1.5;

    margin: 0;

    letter-spacing: 0.5px;
}

/* ==========================================
   SECTION HEADINGS
========================================== */

h1, h2, h3 {

    color: #f3f8ff !important;

    font-weight: 750 !important;
}

h2 {

    border-left: 4px solid #28baff;

    padding-left: 12px;
}

/* ==========================================
   METRIC CARDS
========================================== */

div[data-testid="stMetric"] {

    background:
        linear-gradient(
            145deg,
            #173650,
            #10263d
        );

    border: 1px solid #356383;

    border-radius: 15px;

    padding: 20px;

    box-shadow:
        0 8px 20px rgba(0, 0, 0, 0.15);

    transition: 0.25s ease;
}

div[data-testid="stMetric"]:hover {

    border-color: #38c5ff;

    transform: translateY(-3px);

    box-shadow:
        0 0 18px rgba(0, 175, 255, 0.13);
}

div[data-testid="stMetricLabel"] {

    color: #a9c8e0 !important;
}

div[data-testid="stMetricValue"] {

    color: #ffffff !important;

    font-weight: 800 !important;
}

/* ==========================================
   BUTTON DESIGN
========================================== */

div.stButton > button {

    width: 100%;

    min-height: 45px;

    background:
        linear-gradient(
            135deg,
            #173b5a,
            #112940
        );

    color: white;

    border: 1px solid #386b91;

    border-radius: 10px;

    font-weight: 650;

    transition: all 0.25s ease;
}

div.stButton > button:hover {

    background:
        linear-gradient(
            135deg,
            #17618a,
            #16466b
        );

    color: white;

    border-color: #48d0ff;

    box-shadow:
        0 0 14px rgba(50, 190, 255, 0.20);

    transform: translateY(-2px);
}

/* ==========================================
   FORM DESIGN
========================================== */

div[data-testid="stForm"] {

    background:
        linear-gradient(
            145deg,
            rgba(20, 48, 72, 0.90),
            rgba(10, 29, 48, 0.95)
        );

    border: 1px solid #315879;

    border-radius: 16px;

    padding: 25px;

}

/* ==========================================
   INPUT FIELDS
========================================== */

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] > div {

    background-color: #10283f !important;

    border: 1px solid #315879 !important;

    border-radius: 8px !important;

    color: white !important;
}

input, textarea {

    color: white !important;
}

div[data-baseweb="select"] span {

    color: white !important;
}

/* ==========================================
   DATA TABLES
========================================== */

div[data-testid="stDataFrame"] {

    border: 1px solid #315879;

    border-radius: 12px;

    overflow: hidden;

    background: #10253b;
}

/* ==========================================
   FILE UPLOADER
========================================== */

div[data-testid="stFileUploader"] {

    background: rgba(18, 45, 68, 0.85);

    border: 1px dashed #3988b6;

    border-radius: 12px;

    padding: 15px;
}

/* ==========================================
   INFORMATION BOXES
========================================== */

div[data-testid="stAlert"] {

    border-radius: 12px;

    border: 1px solid #315879;
}

/* ==========================================
   EXPANDER
========================================== */

div[data-testid="stExpander"] {

    background: rgba(17, 42, 64, 0.85);

    border: 1px solid #315879;

    border-radius: 12px;
}

/* ==========================================
   DIVIDERS
========================================== */

hr {

    border-color: #294d6b;

    margin-top: 25px;

    margin-bottom: 25px;
}

/* ==========================================
   FIXED BOTTOM NAVIGATION
========================================== */

.st-key-bottom_navigation {

    position: fixed !important;

    bottom: 0 !important;

    left: 0 !important;

    width: 100% !important;

    z-index: 999999 !important;

    background:
        linear-gradient(
            180deg,
            #0b1c30,
            #061323
        ) !important;

    border-top: 1px solid #38617e;

    padding: 12px 4% 5px 4%;

    box-shadow:
        0 -5px 30px rgba(0, 0, 0, 0.45);
}

/* Navigation buttons */

.st-key-bottom_navigation div.stButton > button {

    min-height: 43px;

    background:
        linear-gradient(
            135deg,
            #173650,
            #10263d
        );

    color: #e9f5ff;

    border: 1px solid #315879;

    border-radius: 10px;

    font-size: 13px;

    font-weight: 650;

    white-space: nowrap;
}

.st-key-bottom_navigation div.stButton > button:hover {

    background: #175078;

    border-color: #45caff;

}

/* ==========================================
   FOOTER
========================================== */

.footer-text {

    color: #9bb8d0;

    text-align: center;

    font-size: 12px;

    padding-top: 12px;

    padding-bottom: 2px;

    letter-spacing: 0.5px;

}

/* ==========================================
   SCROLLBAR
========================================== */

::-webkit-scrollbar {

    width: 8px;
}

::-webkit-scrollbar-track {

    background: #071323;
}

::-webkit-scrollbar-thumb {

    background: #285477;

    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {

    background: #38bfff;
}

/* ==========================================
   MOBILE RESPONSIVENESS
========================================== */

@media (max-width: 768px) {

    .hero {

        padding: 55px 15px;

    }

    .hero h1 {

        font-size: 27px;

    }

    .hero-icon {

        font-size: 55px;

    }

    .st-key-bottom_navigation {

        padding-left: 1%;

        padding-right: 1%;

    }

    .st-key-bottom_navigation div.stButton > button {

        font-size: 10px;

        padding-left: 2px;

        padding-right: 2px;

    }

}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 5. NAVIGATION
# ==========================================================

navigation_items = [
    ("🏠", "Home"),
    ("🎯", "Individual Prediction"),
    ("📈", "Model Performance"),
    ("🔍", "Explainability"),
    ("📁", "Batch CSV Prediction")
]

if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"

page = st.session_state.active_page


# ==========================================================
# 6. HOME PAGE
# ==========================================================

if page == "Home":

    st.html("""
    <div class="hero">

        <div class="hero-content">

            <div class="hero-icon">🎓</div>

            <h1>
                Student Academic Achievement<br>
                Prediction System
            </h1>

        </div>

    </div>
    """)

    st.divider()

    st.subheader("🚀 Application Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**🎯 Individual Student Prediction**")

        st.write(
            "Predict the academic achievement "
            "of an individual student."
        )

        st.markdown("**📁 Batch CSV Prediction**")

        st.write(
            "Upload student records and generate "
            "multiple predictions."
        )

    with col2:

        st.markdown("**📈 Model Performance**")

        st.write(
            "Examine the evaluation metrics "
            "of the final Ridge model."
        )

        st.markdown("**🔍 Model Explainability**")

        st.write(
            "Explore important features using SHAP analysis."
        )

    st.info(
        "Select a section using the navigation bar at the bottom."
    )

    st.divider()

    st.markdown(
        "<h3 style='text-align:center;'>Explore the Platform</h3>",
        unsafe_allow_html=True
    )

    home_columns = st.columns(5)

    home_buttons = [
        ("📊", "Dashboard", "Home"),
        ("🎯", "Individual Prediction", "Individual Prediction"),
        ("📈", "Model Performance", "Model Performance"),
        ("🔍", "Explainability", "Explainability"),
        ("📁", "Batch Prediction", "Batch CSV Prediction")
    ]

    for column, (emoji, label, destination) in zip(
        home_columns,
        home_buttons
    ):

        with column:

            st.markdown(
                f"""
                <div style="
                    background:linear-gradient(135deg,#173650,#10263d);
                    border:1px solid #315879;
                    border-radius:12px;
                    padding:22px 5px;
                    text-align:center;
                    font-size:35px;
                    ">
                    {emoji}
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                label,
                key=f"home_{destination}",
                use_container_width=True
            ):

                st.session_state.active_page = destination
                st.rerun()


# ==========================================================
# 7. INDIVIDUAL STUDENT PREDICTION
# ==========================================================

elif page == "Individual Prediction":

    st.title("🎯 Individual Student Prediction")

    st.write(
        "Enter student information to predict academic achievement."
    )

    with st.form("student_prediction_form"):

        st.subheader("A. Demographic Information")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input("Age", 10, 55, 20)

            gender = st.selectbox(
                "Gender",
                get_category_options("gender")
            )

            residence_type = st.selectbox(
                "Residence Type",
                get_category_options("residence_type")
            )

            parent_education = st.selectbox(
                "Parent Education",
                get_category_options("parent_education")
            )

        with col2:

            household_income_level = st.selectbox(
                "Household Income Level",
                get_category_options("household_income_level")
            )

            first_generation_student = st.selectbox(
                "First Generation Student",
                get_category_options("first_generation_student")
            )

            internet_access = st.selectbox(
                "Internet Access",
                get_category_options("internet_access")
            )

            device_availability = st.selectbox(
                "Device Availability",
                get_category_options("device_availability")
            )

        st.subheader("B. Academic Information")

        col1, col2 = st.columns(2)

        with col1:

            admission_score = st.number_input(
                "Admission Score", 40.0, 100.0, 70.0
            )

            high_school_average = st.number_input(
                "High School Average", 50.0, 95.0, 70.0
            )

            entrance_exam_score = st.number_input(
                "Entrance Exam Score", 300.0, 550.0, 430.0
            )

            assignment_completion_pct = st.number_input(
                "Assignment Completion (%)", 0.0, 100.0, 75.0
            )

            quiz_average = st.number_input(
                "Quiz Average", 0.0, 100.0, 70.0
            )

            midterm_score = st.number_input(
                "Midterm Score", 0.0, 100.0, 70.0
            )

        with col2:

            class_attendance_pct = st.number_input(
                "Class Attendance (%)", 0.0, 100.0, 80.0
            )

            study_hours_week = st.number_input(
                "Study Hours Per Week", 0.0, 70.0, 12.0
            )

            library_visits_month = st.number_input(
                "Library Visits Per Month", 0.0, 100.0, 5.0
            )

            online_learning_hours_week = st.number_input(
                "Online Learning Hours Per Week", 0.0, 80.0, 6.0
            )

            motivation_score = st.number_input(
                "Motivation Score", 20.0, 100.0, 70.0
            )

            study_group_participation = st.selectbox(
                "Study Group Participation",
                get_category_options("study_group_participation")
            )

        submitted = st.form_submit_button(
            "Predict Academic Achievement",
            use_container_width=True
        )

    if submitted:

        academic_assessment_average = (
            assignment_completion_pct
            + quiz_average
            + midterm_score
        ) / 3

        student_data = {

            "age": age,
            "gender": gender,
            "residence_type": residence_type,
            "parent_education": parent_education,
            "household_income_level": household_income_level,
            "first_generation_student": first_generation_student,
            "admission_score": admission_score,
            "high_school_average": high_school_average,
            "entrance_exam_score": entrance_exam_score,
            "study_hours_week": study_hours_week,
            "class_attendance_pct": class_attendance_pct,
            "assignment_completion_pct": assignment_completion_pct,
            "quiz_average": quiz_average,
            "midterm_score": midterm_score,
            "library_visits_month": library_visits_month,
            "online_learning_hours_week": online_learning_hours_week,
            "study_group_participation": study_group_participation,
            "internet_access": internet_access,
            "device_availability": device_availability,
            "motivation_score": motivation_score,
            "academic_assessment_average": academic_assessment_average

        }

        try:

            student_df = pd.DataFrame(
                [student_data],
                columns=feature_names
            )

            prediction = model.predict(student_df)[0]

            st.success("Prediction completed successfully!")

            st.metric(
                "Predicted Academic Achievement",
                f"{prediction:.3f}"
            )

            st.caption(
                "This is a model-generated estimate, "
                "not an official academic result."
            )

            with st.expander("View Student Information"):

                st.dataframe(
                    student_df,
                    use_container_width=True
                )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================================
# 8. BATCH CSV PREDICTION
# ==========================================================

elif page == "Batch CSV Prediction":

    st.title("📁 Batch Student Prediction")

    st.write("Upload student records in CSV format.")

    uploaded_file = st.file_uploader(
        "Upload Student CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.write(f"Total records: {len(batch_data)}")

            st.dataframe(
                batch_data.head(),
                use_container_width=True
            )

            average_columns = [
                "assignment_completion_pct",
                "quiz_average",
                "midterm_score"
            ]

            if (
                "academic_assessment_average" not in batch_data.columns
                and all(
                    column in batch_data.columns
                    for column in average_columns
                )
            ):

                batch_data["academic_assessment_average"] = (
                    batch_data[average_columns].mean(axis=1)
                )

            missing_columns = [
                column
                for column in feature_names
                if column not in batch_data.columns
            ]

            if batch_data.empty:

                st.warning("The CSV file is empty.")

            elif missing_columns:

                st.error(
                    "Missing columns: "
                    + ", ".join(missing_columns)
                )

            elif st.button(
                "Generate Batch Predictions",
                use_container_width=True
            ):

                prediction_data = batch_data[
                    feature_names
                ].copy()

                predictions = model.predict(prediction_data)

                result_data = batch_data.copy()

                result_data[
                    "Predicted_Academic_Achievement"
                ] = predictions

                st.success(
                    f"Successfully predicted {len(result_data)} records."
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    result_data,
                    use_container_width=True
                )

                csv_data = result_data.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv_data,
                    file_name="student_academic_predictions.csv",
                    mime="text/csv"
                )

        except Exception as error:

            st.error(f"CSV processing error: {error}")


# ==========================================================
# 9. MODEL PERFORMANCE
# ==========================================================

elif page == "Model Performance":

    st.title("📈 Model Performance Evaluation")

    st.write(
        "Evaluation of the final Ridge Regression model "
        "using the independent test dataset."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", "0.4555")
    col2.metric("MSE", "0.3268")
    col3.metric("RMSE", "0.5717")

    st.metric("R² Score", "0.2035")

    st.divider()

    st.subheader("Model Configuration")

    col1, col2 = st.columns(2)

    with col1:

        st.write("**Algorithm:** Ridge Regression")
        st.write("**Regularization Alpha:** 100")
        st.write("**Training Samples:** 1,603")

    with col2:

        st.write("**Testing Samples:** 401")
        st.write("**Processed Features:** 37")
        st.write("**Original Input Features:** 21")

    st.divider()

    performance_data = pd.DataFrame({

        "Evaluation Metric": [
            "Mean Absolute Error (MAE)",
            "Mean Squared Error (MSE)",
            "Root Mean Squared Error (RMSE)",
            "R² Score"
        ],

        "Value": [
            0.4555,
            0.3268,
            0.5717,
            0.2035
        ]

    })

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The R² score of 0.2035 indicates that the model "
        "explains approximately 20.35% of the variation "
        "in academic achievement in the test dataset."
    )


# ==========================================================
# 10. MODEL EXPLAINABILITY
# ==========================================================

elif page == "Explainability":

    st.title("🔍 Model Explainability")

    st.write("""
    SHAP (SHapley Additive exPlanations) helps explain
    feature contributions to model predictions.
    """)

    shap_file = RESULTS_DIR / "shap_feature_importance.csv"

    if shap_file.is_file():

        try:

            shap_data = pd.read_csv(shap_file)

            importance_column = "Mean Absolute SHAP Value"

            if not {
                "Feature",
                importance_column
            }.issubset(shap_data.columns):

                st.error("Required SHAP columns were not found.")

            else:

                shap_data[importance_column] = pd.to_numeric(
                    shap_data[importance_column],
                    errors="coerce"
                )

                shap_data = shap_data.dropna(
                    subset=[importance_column]
                ).sort_values(
                    importance_column,
                    ascending=False
                )

                top_features = shap_data.head(15)

                st.subheader("Top 15 Important Features")

                st.dataframe(
                    top_features,
                    use_container_width=True,
                    hide_index=True
                )

                st.subheader("SHAP Feature Importance")

                st.bar_chart(
                    top_features.set_index("Feature")[
                        importance_column
                    ],
                    horizontal=True
                )

                st.divider()

                st.subheader("Interpretation")

                st.write("""
                Mean Absolute SHAP Value measures the average
                magnitude of each feature's contribution.

                Higher values indicate greater average influence
                on model predictions.

                These values do not independently show whether
                a feature increases or decreases the prediction.
                """)

        except Exception as error:

            st.error(f"SHAP processing error: {error}")

    else:

        st.warning(f"SHAP file not found: {shap_file}")

    st.divider()

    st.subheader("Other Explainability Results")

    for filename in [
        "ridge_coefficient_analysis.csv",
        "ridge_permutation_importance.csv"
    ]:

        file_path = RESULTS_DIR / filename

        if file_path.is_file():

            with st.expander(filename):

                try:

                    data = pd.read_csv(file_path)

                    st.dataframe(
                        data,
                        use_container_width=True,
                        hide_index=True
                    )

                except Exception as error:

                    st.error(str(error))


# ==========================================================
# 11. FIXED BOTTOM NAVIGATION AND FOOTER
# ==========================================================

with st.container(key="bottom_navigation"):

    nav_columns = st.columns(5)

    for column, (emoji, label) in zip(
        nav_columns,
        navigation_items
    ):

        with column:

            if st.button(
                f"{emoji}  {label}",
                key=f"navigation_{label}",
                use_container_width=True,
                type="primary" if page == label else "secondary"
            ):

                st.session_state.active_page = label
                st.rerun()

    st.markdown(
        """
        <div class="footer-text">
            Data Mining Project | 2026/2027
        </div>
        """,
        unsafe_allow_html=True
    )
