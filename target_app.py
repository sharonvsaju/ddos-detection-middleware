# target_app.py
# This is the "real web app" that we are protecting.
# In a real scenario, this would be someone's actual website or API.

from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Hello! This is the protected web app."}

@app.get("/login")
def login():
    return {"message": "Login page"}

@app.get("/api/data")
def data():
    return {"message": "Some sensitive data endpoint"} 

