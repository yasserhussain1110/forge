import uvicorn

def main():
    uvicorn.run("toy:app", app_dir="src/scratch", port=8000)
