# Native GUI

The native Windows interface is written in C++17 with wxWidgets 3.2.12. It launches the
colocated `sd-cli.exe` to generate images.

## Usage

See the [project README](../README.md) for model installation and initial setup. Start
`anima-gui.exe` from the directory containing the engine and `models-win/`.

- Input: positive and negative prompts (tabs), optional SnapRef reference images,
  optional LLLite control image.
- Generation settings: model, first-pass width and height, steps, CFG, seed, threads,
  scheduler and Hires.
- Result: generated image, elapsed time and configurable output folder. The default
  output folder is `outpts` under the current working directory.

Hires doubles both dimensions. The GUI uses the Euler sampler. Base and Turbo have
different starting presets; see the project README.

Install only the optional adapter models you want to use. Image generation remains
available without them. Restart the GUI after installing additional models.

## Limitations

Hires cannot be combined with LLLite.

## Building

Run `build-gui.bat` from the repository root. The script downloads the pinned wxWidgets
archive and checks its checksum, then builds the GUI using Visual Studio and CMake.

Source: `gui/main.cpp`, `gui/CMakeLists.txt`.

## License

See [NOTICE.md](../NOTICE.md) and `licenses/` for wxWidgets and third-party license
notices.
