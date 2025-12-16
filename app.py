from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from recommender import load_recommender

app = FastAPI(title="Movie Recommender 🎬")

templates = Jinja2Templates(directory="templates")

recommender = load_recommender()


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "results": None,
            "movie": ""
        }
    )


@app.post("/recommend", response_class=HTMLResponse)
def recommend(
    request: Request,
    movie: str = Form(...)
):
    results = recommender.recommend_by_title(movie, top_n=5)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "movie": movie,
            "results": results
        }
    )
