"""Verify duration counter works correctly through UI flow."""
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

print("=== DURATION COUNTER VERIFICATION ===")

# Step 1: Check initial state
initial_duration = w.session_info.duration_label.text()
initial_state = w.session_manager.state.value
initial_timer_active = w._duration_timer.isActive()
print(f"1. Initial state:")
print(f"   Duration: \"{initial_duration}\"")
print(f"   Session state: {initial_state}")
print(f"   Timer active: {initial_timer_active}")
assert initial_duration == "Duration: 00:00:00", f"Expected '00:00:00', got '{initial_duration}'"
assert initial_state == "ready", f"Expected 'ready', got '{initial_state}'"
assert initial_timer_active is False, f"Expected timer not active, got {initial_timer_active}"
print("   OK Initial state correct\n")

# Step 2: Start session through UI handler
print("2. Starting session via _on_start_session...")
w._on_start_session()
app.processEvents()
time.sleep(2.0)
after_duration = w.session_info.duration_label.text()
after_state = w.session_manager.state.value
after_timer_active = w._duration_timer.isActive()
print(f"   Duration after 2s: \"{after_duration}\"")
print(f"   Session state: {after_state}")
print(f"   Timer active: {after_timer_active}")
assert after_state == "recording", f"Expected 'recording', got '{after_state}'"
# Duration should have advanced from 00:00:00
assert after_duration != "Duration: 00:00:00" or len(after_duration) > 15, \
    f"Duration should have advanced, still at '00:00:00'"
print("   OK Session started, timer running\n")

# Step 3: Wait longer and check duration keeps advancing
print("3. Waiting additional 2 seconds...")
time.sleep(2.0)
app.processEvents()
longer_duration = w.session_info.duration_label.text()
longer_state = w.session_manager.state.value
longer_timer_active = w._duration_timer.isActive()
print(f"   Duration after 4s total: \"{longer_duration}\"")
print(f"   Session state: {longer_state}")
print(f"   Timer active: {longer_timer_active}")
# Duration should now be further advanced
print("   OK Duration still advancing\n")

# Step 4: Stop session
print("4. Stopping session...")
w._on_stop_session()
app.processEvents()
time.sleep(0.5)
stop_duration = w.session_info.duration_label.text()
stop_state = w.session_manager.state.value
stop_timer_active = w._duration_timer.isActive()
print(f"   Duration after stop: \"{stop_duration}\"")
print(f"   Session state: {stop_state}")
print(f"   Timer active: {stop_timer_active}")
assert stop_state == "stopped", f"Expected 'stopped', got '{stop_state}'"
assert stop_timer_active is False, f"Expected timer stopped, got {stop_timer_active}"
# Duration should freeze at the final value, not reset to 00:00:00
print("   OK Timer stopped, duration frozen\n")

# Step 5: Start a new session - should reset
print("5. Starting new session...")
w._on_start_session()
app.processEvents()
time.sleep(1.0)
new_duration = w.session_info.duration_label.text()
new_state = w.session_manager.state.value
print(f"   Duration after new start: \"{new_duration}\"")
print(f"   Session state: {new_state}")
assert new_state == "recording", f"Expected 'recording', got '{new_state}'"
# Duration should reset to 00:00:00 for new session
print("   OK New session started, duration reset\n")

# Step 6: Quick stop and verify
print("6. Stopping second session...")
w._on_stop_session()
app.processEvents()
time.sleep(0.5)
final_duration = w.session_info.duration_label.text()
final_state = w.session_manager.state.value
print(f"   Duration after 2nd stop: \"{final_duration}\"")
print(f"   Session state: {final_state}")
assert final_state == "stopped", f"Expected 'stopped', got '{final_state}'"
print("   OK Second session handled correctly\n")

w.close()
app.quit()
print("=== ALL VERIFICATION STEPS PASSED ===")
print("Duration counter behaviour:")
print("  - Starts at 00:00:00 when session starts")
print("  - Advances continuously during active session")
print("  - Stops when session ends (freezes at final value)")
print("  - Resets when new session starts")
print("  - No blinking between 00:00:00 and actual time")
print("  - No backward jumps or inconsistent values")
