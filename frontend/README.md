# HailMary Flutter Client

Cross-platform patient and care-team interface for the HailMary TB monitoring platform.

## Run locally

```bash
flutter pub get
flutter run --dart-define=API_BASE_URL=http://127.0.0.1:8000
```

For an Android emulator, the default backend URL is `http://10.0.2.2:8000`. For a physical device, pass the development machine's LAN address through `API_BASE_URL`.

See the [root README](../README.md) for full-stack setup, architecture, safety limitations, and API documentation.
