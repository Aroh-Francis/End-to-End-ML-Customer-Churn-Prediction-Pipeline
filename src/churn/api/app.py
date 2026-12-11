"""FastAPI and Gradio application for serving churn predictions."""

from fastapi import FastAPI
from pydantic import BaseModel
import gradio as gr
from churn.serving.inference import predict

app = FastAPI(
    title="Francis' Customer Churn Prediction API",
    description="ML API for predicting customer churn in telecommunications industry",
    version="1.0.0"
)


@app.get("/")
def root():
    """
    Report application health for monitoring and load-balancer checks.
    """
    return {"status": "ok"}


class CustomerData(BaseModel):
    """
    Input schema for customer churn prediction.

    Contains the 18 features required by the churn model.
    The fields retain the structure of the original dataset.
    """
    gender: str
    Partner: str
    Dependents: str
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    tenure: int
    MonthlyCharges: float
    TotalCharges: float


@app.post("/predict")
def get_prediction(data: CustomerData):
    """
    Generate a churn prediction for the submitted customer data.

    The endpoint:
    1. Accepts validated data from the Pydantic model.
    2. Uses the inference pipeline to transform and score the features.
    3. Returns the prediction as JSON.

    Example responses:
    - {"prediction": "Likely to churn"} or {"prediction": "Not likely to churn"}
    - {"error": "error_message"} when prediction fails.
    """
    try:
        result = predict(data.dict())
        return {"prediction": result}
    except Exception as e:
        return {"error": str(e)}


def gradio_interface(
    gender, Partner, Dependents, PhoneService, MultipleLines,
    InternetService, OnlineSecurity, OnlineBackup, DeviceProtection,
    TechSupport, StreamingTV, StreamingMovies, Contract,
    PaperlessBilling, PaymentMethod, tenure, MonthlyCharges, TotalCharges
):
    """
    Convert Gradio form values into customer data and run the predictor.

    The function:
    1. Reads values from the Gradio controls.
    2. Builds a dictionary that follows the API schema.
    3. Sends the data through the same inference pipeline as the API.
    4. Returns a readable prediction result.

    """
    data = {
        "gender": gender,
        "Partner": Partner,
        "Dependents": Dependents,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "tenure": int(tenure),
        "MonthlyCharges": float(MonthlyCharges),
        "TotalCharges": float(TotalCharges),
    }

    result = predict(data)
    return str(result)


demo = gr.Interface(
    fn=gradio_interface,
    inputs=[
        gr.Dropdown(["Male", "Female"], label="Gender", value="Male"),
        gr.Dropdown(["Yes", "No"], label="Partner", value="No"),
        gr.Dropdown(["Yes", "No"], label="Dependents", value="No"),

        gr.Dropdown(["Yes", "No"], label="Phone Service", value="Yes"),
        gr.Dropdown(["Yes", "No", "No phone service"],
                    label="Multiple Lines", value="No"),

        gr.Dropdown(["DSL", "Fiber optic", "No"],
                    label="Internet Service", value="Fiber optic"),
        gr.Dropdown(["Yes", "No", "No internet service"],
                    label="Online Security", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"],
                    label="Online Backup", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"],
                    label="Device Protection", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"],
                    label="Tech Support", value="No"),
        gr.Dropdown(["Yes", "No", "No internet service"],
                    label="Streaming TV", value="Yes"),
        gr.Dropdown(["Yes", "No", "No internet service"],
                    label="Streaming Movies", value="Yes"),

        gr.Dropdown(["Month-to-month", "One year", "Two year"],
                    label="Contract", value="Month-to-month"),
        gr.Dropdown(["Yes", "No"], label="Paperless Billing", value="Yes"),
        gr.Dropdown([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ], label="Payment Method", value="Electronic check"),

        gr.Number(label="Tenure (months)", value=1, minimum=0, maximum=100),
        gr.Number(label="Monthly Charges ($)",
                  value=85.0, minimum=0, maximum=200),
        gr.Number(label="Total Charges ($)",
                  value=85.0, minimum=0, maximum=10000),
    ],
    outputs=gr.Textbox(label="Churn Prediction", lines=2),
    title=" Francis' Telco Customer Churn Predictor",
    description="""
    ### Welcome to Francis's Churn Prediction Workspace

    **Estimate customer churn risk with machine learning**
    
    Enter customer details below to receive a prediction. This XGBoost model was trained on
    historical telecom data to identify customers who may leave.
    
     **Tip**: Customers with month-to-month contracts, fiber-optic internet, and electronic check
    payments may have a higher likelihood of churn.
    """,
    examples=[
        ["Female", "No", "No", "Yes", "No", "Fiber optic", "No", "No", "No",
         "No", "Yes", "Yes", "Month-to-month", "Yes", "Electronic check",
         1, 85.0, 85.0],
        ["Male", "Yes", "Yes", "Yes", "Yes", "DSL", "Yes", "Yes", "Yes",
         "Yes", "No", "No", "Two year", "No", "Credit card (automatic)",
         60, 45.0, 2700.0]
    ],
    theme=gr.themes.Soft()
)

app = gr.mount_gradio_app(
    app,
    demo,
    path="/ui"
)
