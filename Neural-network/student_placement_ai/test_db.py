import mysql.connector

db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="12345678",
    database="placement_db"
)

print("Database Connected Successfully!")