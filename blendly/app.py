import mysql.connector
from mysql.connector import Error
from datetime import datetime, timedelta

# --- DATABASE CONNECTION SETUP ---
# Make sure to replace 'YOUR_PASSWORD_HERE' with your actual MySQL password.
db_config = {
    'host': 'localhost',
    'user': 'root',
    'password': '4109', # Use the password you set
    'database': 'blendly_db',
    'port': 3306 
}

def get_db_connection():
    """Establishes and returns a database connection."""
    try:
        conn = mysql.connector.connect(**db_config)
        if conn.is_connected():
            return conn
    except Error as e:
        print(f"❌ Error connecting to MySQL: {e}")
        return None

def get_dashboard_stats(user_id):
    """Fetches and calculates dashboard stats for a given user from the database."""
    conn = get_db_connection()
    if not conn:
        return { "error": "Database connection failed." }

    cursor = conn.cursor(dictionary=True)
    stats = {
        "totalHours": 0,
        "goldenHour": "N/A",
        "sessionsWeek": 0,
        "studyStreak": 0 # We will implement this later
    }

    try:
        # 1. Calculate Total Study Hours
        query_total_hours = "SELECT SUM(duration_minutes) as total_minutes FROM StudySessions WHERE user_id = %s"
        cursor.execute(query_total_hours, (user_id,))
        result = cursor.fetchone()
        if result and result['total_minutes']:
            stats['totalHours'] = round(result['total_minutes'] / 60, 1)

        # 2. Calculate Sessions This Week
        one_week_ago = datetime.now() - timedelta(days=7)
        query_sessions_week = "SELECT COUNT(*) as week_sessions FROM StudySessions WHERE user_id = %s AND start_time >= %s"
        cursor.execute(query_sessions_week, (user_id, one_week_ago))
        result = cursor.fetchone()
        if result:
            stats['sessionsWeek'] = result['week_sessions']

        # 3. Calculate Golden Hour (most frequent study hour)
        query_golden_hour = """
            SELECT HOUR(start_time) as hour, COUNT(*) as count 
            FROM StudySessions 
            WHERE user_id = %s 
            GROUP BY hour 
            ORDER BY count DESC 
            LIMIT 1
        """
        cursor.execute(query_golden_hour, (user_id,))
        result = cursor.fetchone()
        if result:
            hour = result['hour']
            period = "AM" if 0 <= hour < 12 else "PM"
            display_hour = hour % 12
            if display_hour == 0: display_hour = 12
            stats['goldenHour'] = f"{display_hour} {period}"

    except Error as e:
        print(f"Database query error: {e}")
    finally:
        cursor.close()
        conn.close()

    return stats