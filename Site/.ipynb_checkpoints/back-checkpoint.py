from flask import Flask, request, render_template_string
import sqlite3

app = Flask(__name__)

HTML = """
<form method="GET">
  <input type="text" name="q" placeholder="Search...">
  <input type="submit" value="Search">
</form>
<ul>
{% for item in results %}
  <li>{{ item[0] }}</li>
{% endfor %}
</ul>
"""

@app.route("/", methods=["GET"])
def home():
    query = request.args.get("q", "")
    conn = sqlite3.connect("mydata.db")
    cur = conn.cursor()
    cur.execute("SELECT name FROM items WHERE name LIKE ?", ('%' + query + '%',))
    results = cur.fetchall()
    conn.close()
    return render_template_string(HTML, results=results)

if __name__ == "__main__":
    app.run(debug=True)
