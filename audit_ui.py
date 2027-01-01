"""Complete UI audit script."""
import sys
import time

sys.path.insert(0, r"C:\Users\theat\OneDrive\Desktop\BE_Project\my_app\app_work\src")

from PySide6.QtWidgets import QApplication
app = QApplication.instance()
if app is None:
    app = QApplication([])

from ui.main_window import MainWindow
window = MainWindow()
window.show()

def log(s):
    print(s)
    app.processEvents()

log("=== UI AUDIT START ===\n")

# 1. Main application window startup
log("1. MAIN WINDOW STARTUP")
log(f"   Window title: {window.windowTitle()}")
log(f"   Window size: {window.width()}x{window.height()}")
log(f"   Central widget: {window.centralWidget() is not None}")

# 2. All existing buttons and their signal-slot connections
log("\n2. BUTTONS AND SIGNAL-SLOT CONNECTIONS")
log(f"   Session controls created: {hasattr(window, 'session_controls')}")
if hasattr(window, 'session_controls'):
    sc = window.session_controls
    log(f"   Start button: {sc.btn_start.text()}")
    log(f"   Pause button: {sc.btn_pause.text()}")
    log(f"   Resume button: {sc.btn_resume.text()}")
    log(f"   Stop button: {sc.btn_stop.text()}")
    # Check connections
    start_conn = sc.btn_start.signals() if hasattr(sc.btn_start, 'signals') else 'check manually'
    log(f"   Start button clicked connections: {sc.btn_start.clicked.emit}")

# 3. Start Session and End Session controls
log("\n3. START/END SESSION CONTROLS")
log(f"   Session manager state: {window.session_manager.state.value if window.session_manager else 'None'}")

# 4. Session status indicators
log("\n4. SESSION STATUS INDICATORS")
if hasattr(window, 'overall_status'):
    log(f"   Overall status indicator: {window.overall_status._status}")
log(f"   Session info panel: {window.session_info is not None}")
if window.session_info:
    log(f"   Duration label: {window.session_info.duration_label.text()}")
    log(f"   Session ID label: {window.session_info.session_id_label.text()}")
    log(f"   Modalities label: {window.session_info.modalities_label.text()}")

# 5. Duration counter
log("\n5. DURATION COUNTER")
if window.session_info and window.session_info.duration_label:
    log(f"   Duration label text: '{window.session_info.duration_label.text()}'")
    # Check format
    dur_text = window.session_info.duration_label.text()
    if dur_text.startswith("Duration:"):
        dur_value = dur_text.replace("Duration:", "").strip()
        log(f"   Duration value: '{dur_value}'")
        # Check HH:MM:SS format
        parts = dur_value.split(":")
        log(f"   Duration components: {len(parts)} parts: {parts}")

# 6. Camera preview and its visibility
log("\n6. CAMERA PREVIEW")
if hasattr(window, 'camera_preview'):
    log(f"   Camera preview widget: {window.camera_preview is not None}")
    log(f"   Camera preview visible: {window.camera_preview.isVisible()}")
    log(f"   Camera preview text: '{window.camera_preview.text()}'")
else:
    log("   No camera_preview attribute")

# 7. Facial analysis values and indicators
log("\n7. FACIAL ANALYSIS VALUES AND INDICATORS")
if hasattr(window, 'face_analysis'):
    fas = window.face_analysis
    log(f"   Face analysis panel created: True")
    # Check various metrics
    attrs = ['face_detected_label', 'state_label', 'confidence_label', 
             'baseline_label', 'eye_openness_label', 'blink_rate_label',
             'mouth_openness_label', 'mouth_width_label', 'movement_label',
             'symmetry_label', 'head_pose_label']
    for attr in attrs:
        if hasattr(fas, attr):
            val = getattr(fas, attr).text()
            log(f"   {attr}: '{val}'")
        else:
            log(f"   {attr}: NOT FOUND")
else:
    log("   No face_analysis attribute")

# 8. Audio analysis values and indicators
log("\n8. AUDIO ANALYSIS VALUES AND INDICATORS")
if hasattr(window, 'audio_analysis'):
    aud = window.audio_analysis
    log(f"   Audio analysis panel created: True")
    attrs = ['voice_activity_label', 'state_label', 'confidence_label',
             'baseline_label', 'pitch_label', 'pitch_var_label',
             'energy_label', 'energy_var_label', 'zcr_label',
             'voiced_ratio_label', 'spectral_centroid_label']
    for attr in attrs:
        if hasattr(aud, attr):
            val = getattr(aud, attr).text()
            log(f"   {attr}: '{val}'")
        else:
            log(f"   {attr}: NOT FOUND")
else:
    log("   No audio_analysis attribute")

# 9. Keyboard analysis values and indicators
log("\n9. KEYBOARD ANALYSIS VALUES AND INDICATORS")
if hasattr(window, 'keyboard_analysis'):
    kw = window.keyboard_analysis
    log(f"   Keyboard analysis panel created: True")
    # Check key metrics
    attrs = ['rhythm_label', 'state_label', 'typing_speed_label',
             'iki_label', 'correction_rate_label', 'sample_progress_label',
             'input_field']
    for attr in attrs:
        if hasattr(kw, attr):
            val = getattr(kw, attr).text() if hasattr(getattr(kw, attr), 'text') else 'N/A'
            log(f"   {attr}: '{val}'")
        else:
            log(f"   {attr}: NOT FOUND")
else:
    log("   No keyboard_analysis attribute")

# 10. Multimodal/human-state results displayed on the dashboard
log("\n10. MULTIMODAL/HUMAN-STATE RESULTS")
if hasattr(window, 'overall_human_state'):
    ohs = window.overall_human_state
    log(f"   Overall human state panel: True")
    if hasattr(ohs, 'state_label'):
        val = ohs.state_label.text() if hasattr(ohs.state_label, 'text') else 'N/A'
        log(f"   State label: '{val}'")
else:
    log("   No overall_human_state attribute")

if hasattr(window, 'explanation_panel'):
    ep = window.explanation_panel
    log(f"   Explanation panel: True")
else:
    log("   No explanation_panel attribute")

if hasattr(window, 'multimodal_contribution'):
    mc = window.multimodal_contribution
    log(f"   Multimodal contribution panel: True")
else:
    log("   No multimodal_contribution attribute")

# 11. UI refresh and update mechanisms
log("\n11. UI REFRESH AND UPDATE MECHANISMS")
# Check timers
timers = {
    '_duration_timer': window._duration_timer,
    '_face_analysis_timer': window._face_analysis_timer,
    '_audio_analysis_timer': window._audio_analysis_timer,
    '_keyboard_analysis_timer': window._keyboard_analysis_timer,
}
for name, timer in timers.items():
    if timer:
        log(f"   {name}: interval={timer.interval()}ms, active={timer.isActive()}")
    else:
        log(f"   {name}: NOT FOUND")

# 12. Error messages and status messages
log("\n12. ERROR AND STATUS MESSAGES")
if hasattr(window, 'statusBar'):
    log(f"   Status bar: {window.statusBar().showMessage() if window.statusBar else 'None'}")

# Check session state transitions
log("\n--- SESSION STATE TRANSITION TEST ---")
log(f"Initial state: {window.session_manager.state.value}")

# Test starting a session
log("\nStarting session...")
result = window.session_manager.start_session()
log(f"start_session result: {result}")
log(f"State after start: {window.session_manager.state.value}")
log(f"duration_ms: {window.session_manager.metadata.duration_ms if window.session_manager.metadata else 'None'}")
log(f"Duration label after start: '{window.session_info.duration_label.text}'")

# Wait a bit
time.sleep(2.0)
log(f"Duration label after 2s: '{window.session_info.duration_label.text()}'")

# Stop session
log("\nStopping session...")
result = window.session_manager.stop_session()
log(f"stop_session result: {result}")
log(f"State after stop: {window.session_manager.state.value}")
log(f"duration_ms: {window.session_manager.metadata.duration_ms if window.session_manager.metadata else 'None'}")
log(f"Duration label after stop: '{window.session_info.duration_label.text()}'")

log("\n=== UI AUDIT COMPLETE ===")

window.close()
app.quit()
