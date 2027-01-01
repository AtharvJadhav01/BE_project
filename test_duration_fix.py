"""Test duration counter fix."""
import sys
import time

sys.path.insert(0, r"C:\Users\theat\OneDrive\Desktop\BE_Project\my_app\app_work\src")

from PySide6.QtWidgets import QApplication
app = QApplication.instance()
if app is None:
    app = QApplication([])

from ui.main_window import MainWindow
w = MainWindow()
w.show()

print("=== DURATION COUNTER STATUS ===")
print(f"Duration label: \"{w.session_info.duration_label.text()}\"")
print(f"Session state: {w.session_manager.state.value}")
print(f"Duration timer active: {w._duration_timer.isActive()}")

# Start session
print("\n--- Starting session ---")
w.session_manager.start_session()
app.processEvents()
time.sleep(1.5)
print(f"After 1.5s - Duration: \"{w.session_info.duration_label.text()}\"")
print(f"After 1.5s - State: {w.session_manager.state.value}")
print(f"After 1.5s - Timer active: {w._duration_timer.isActive()}")

# Stop session
print("\n--- Stopping session ---")
w.session_manager.stop_session()
app.processEvents()
time.sleep(0.5)
print(f"After stop - Duration: \"{w.session_info.duration_label.text()}\"")
print(f"After stop - State: {w.session_manager.state.value}")
print(f"After stop - Timer active: {w._duration_timer.isActive()}")

w.close()
app.quit()
print("\n=== DONE ===")
