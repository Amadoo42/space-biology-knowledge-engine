# init_db.py
import sqlite3

def init_db():
    conn = sqlite3.connect("mydata.db")
    cur = conn.cursor()

    # Create table
    cur.execute("DROP TABLE IF EXISTS items")
    cur.execute("""
    CREATE TABLE items (
        id   INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL
    )
    """)

    # Sample data
    sample = [
        ("Apple",),
        ("Banana",),
        ("Orange",),
        ("Mango",),
        ("Pineapple",),
        ("Grapes",),
        ("Watermelon",)
    ]
    cur.executemany("INSERT INTO items (name) VALUES (?)", sample)
    conn.commit()
    conn.close()
    print("Initialized mydata.db with sample rows.")

if __name__ == "__main__":
    init_db()
