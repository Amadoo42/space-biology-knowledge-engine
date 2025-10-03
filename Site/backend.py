# backend.py
from flask import Flask, request, render_template, url_for
import sqlite3
import os

app = Flask(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "mydata.db")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@app.route("/", methods=["GET"])
def home():
    # results=None so template doesn't show "No results" on first load
    return render_template("index.html", results=None)

@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    results = []
    if query:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT name FROM items WHERE name LIKE ?", (f"%{query}%",))
        rows = cur.fetchall()
        conn.close()
        # Convert rows to simple list of strings
        results = [row["name"] for row in rows]
    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)
