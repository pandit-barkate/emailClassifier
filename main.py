# pip install pydantic fastapi uvicorn 
# % pip freeze > requirements.txt

from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# create Fastapi application 

app = FastAPI(
    title = 'ML Model API',
    description='This API allows to make pred '
)

# load modle 
model = joblib.load('emailClassifier.pkl')
vectorizer = joblib.load('cv.pkl')

#validation calss for input data

class message(BaseModel):
    message: str




# define prediction endpoint
@app.get("/")
def home():
    return {"message": "Welcome to the ML Model API. Use the /predict endpoint to make predictions."}

# predict endpoint
@app.post('/predict')
def predict(message: message):
    # transform the input message using the vectorizer
    transformed_message = vectorizer.transform([message.message])

    # make prediction using the pre-trained model
    prediction = model.predict(transformed_message)

    return{'prediction': prediction[0]}

# uvicorn main:app --reload.  ==>> this is command to run 
# render.com => for deplying the backen 
