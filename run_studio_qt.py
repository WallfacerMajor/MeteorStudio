"""Launch the MeteorStudio Qt workbench without loading the legacy UI."""

import multiprocessing


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from inference_runtime import enable_local_directml

    enable_local_directml()
    from studio_qt.app import main

    raise SystemExit(main())
