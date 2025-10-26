import java.awt.*;
import java.awt.TrayIcon.MessageType;

public class SystemNotifier {

    public static void main(String[] args) {
        // You can call this method from anywhere in your application
        showNotification();
    }

    public static void showNotification() {
        // 1. Check if the SystemTray is supported on the current system.
        if (!SystemTray.isSupported()) {
            System.err.println("System tray not supported!");
            return;
        }

        // 2. Get the SystemTray instance.
        SystemTray tray = SystemTray.getSystemTray();

        // 3. Create an Image for the icon.
        // Make sure you have an icon image (e.g., 'icon.png') in your project's path.
        // A 16x16 or 32x32 pixel image is standard.
        Image image = Toolkit.getDefaultToolkit().createImage("icon.png");

        // 4. Create a TrayIcon.
        // The second argument is the tooltip text that appears when you hover over the icon.
        TrayIcon trayIcon = new TrayIcon(image, "FocusFlow AI Notification");
        
        // Let the system resize the image if needed
        trayIcon.setImageAutoSize(true);

        try {
            // 5. Add the icon to the system tray.
            tray.add(trayIcon);

            // 6. Display the notification!
            // This is the part that creates the pop-up message.
            // For your FocusFlow AI project, this is where you'd put your message.
            trayIcon.displayMessage(
                "FocusFlow AI", // Title of the notification
                "Time for a 5-minute break!", // Content of the notification
                MessageType.INFO // Type of message (INFO, WARNING, ERROR, NONE)
            );

        } catch (AWTException e) {
            System.err.println("TrayIcon could not be added.");
            e.printStackTrace();
        }
    }
}