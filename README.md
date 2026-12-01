# GimmickScanTangan — Inauguration Biometric Palm & Face Gimmick System

Sistem gimik perasmian interaktif berasaskan Python, MediaPipe, OpenCV DNN (SFace), FFmpeg DirectShow, dan OBS Studio WebSocket.

## Ciri-Ciri Utama
- **All-in-One Control Center GUI (`inauguration_control_gui.py`)**:
  - Pemilihan kamera & *USB Video Capture Card* secara *live* (DirectShow FFmpeg low-latency pipe).
  - Kawalan *Flip Horizontal / Vertical*, resolusi, dan butang **Reset All Settings to Default**.
  - **Halaman `1. Normal Video` (AI Speaker Tracker)**:
    - *Face Tracking Biasa* atau *Berdasarkan Gambar Rujukan* (OpenCV SFace 128-D DNN untuk mengunci penceramah sasaran di pentas yang mempunyai ramai orang).
    - Analisis arah pandangan muka 3D (*Head Yaw* + halaju pergerakan) untuk *Predictive Look-Ahead*.
    - Suis *Debug HUD* (boleh dipapar pada GUI sahaja supaya strim OBS kekal bersih).
- **5 Mod Aliran Gimik**:
  1. **5-Stage VIP Tracker**: Normal Video → Tekan `Y` (+30% Zoom + *Auto-Follow*) → Tunjuk Tapak Tangan (*Hand Scan HUD*) → Pengesahan Wajah 3D (*Face Confirm HUD*) → `ACCESS GRANTED !!` + OBS Stinger Transition.
  2. **Dual-Biometric**: Imbasan Tapak Tangan → Pengecaman Muka 3D → `ACCESS GRANTED !!`.
  3. **Single Palm Biometric**: Zoom 5 saat ke Tapak Tangan → HUD Pengesahan → OBS Scene Switch.
  4. **3-VIP Trinity Energy Triangle**: 3 Perasmi serentak membentuk Segitiga Tenaga & Reaktor Pusat.
  5. **3-VIP Sequential Spotlight**: Sorotan kamera bergilir VIP 1 → VIP 2 → VIP 3 → Finale.
- **Aliran 3-Scene OBS Automatik & 2 Video Transparent Stinger**:
  - **Scene 1 (`Scanning`)**: Strim langsung kamera + HUD melalui `http://localhost:5050/camera`.
  - **Stinger 1 (`obs_stinger_transition.webm`)**: Transisi lutsinar (VP9 Alpha 1080p 60fps) ke Scene 2.
  - **Scene 2 (`GimmickVideo`)**: HUD Sci-Fi + *Countdown 10 hingga 0* (`http://localhost:5050/gimmick_hud`).
  - **Stinger 2 (`obs_stinger_scene3.webm`)**: Transisi lutsinar kedua ke Scene 3 sebaik sahaja *countdown* tamat pada `0`.
  - **Scene 3 (`Video`)**: Video perasmian sebenar.

## Pemasangan & Pelancaran
1. Pastikan Python 3.10+ dan `ffmpeg` dipasang di dalam sistem PATH.
2. Pasang pustaka Python yang diperlukan:
   ```powershell
   pip install -r requirements.txt
   ```
3. Jalankan Control Center GUI dengan dwi-klik `Launch_Control_GUI.bat` atau melalui terminal:
   ```powershell
   python inauguration_control_gui.py
   ```

## Konfigurasi OBS Studio
1. Aktifkan **Tools → WebSocket Server Settings** (Port `4455`) dan masukkan kata laluan di dalam tab **OBS & Titles** dalam GUI.
2. Tambah **Browser Source** di Scene `Scanning`:
   - URL: `http://localhost:5050/camera` (`1920x1080` atau `1280x720`)
3. Tambah **Browser Source** di Scene `GimmickVideo`:
   - URL: `http://localhost:5050/gimmick_hud` (`1920x1080`)
   - Tandakan **Refresh browser when scene becomes active**.
4. Tambah transisi **Stinger** menggunakan `obs_stinger_transition.webm` dan `obs_stinger_scene3.webm` (*Transition Point*: `850 ms`).
