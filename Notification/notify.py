# Import the 'notification' feature from the plyer library
from plyer import notification
import time

# Check if the platform is supported before sending a notification
if notification:
    notification.notify(
        title='FocusFlow AI',
        message='Time for a 5-minute break! ☕',
        app_name='FocusFlow AI',
        # For Windows, the icon must be in .ico format
        # For macOS, it can be .icns
        # For Linux, it's often .png
        app_icon='icon2.ico', 
        timeout=10  # Notification will disappear after 10 seconds
    )
    
    # You can add a small delay to ensure the notification is seen
    # before the script finishes.
    print("Notification sent!")
    time.sleep(12) # Wait for 12 seconds
    print("Script finished.")
else:
    print("Desktop notifications not supported on this platform.")