# Celantur SDK Examples

The [Celantur](https://www.celantur.com) SDK provides privacy-preserving image blurring through automatic anonymisation of faces and license plates.

This repository contains example programs that show how to integrate the [Celantur SDK](https://doc.celantur.com/sdk/getting-started) into your application.

## Prerequisites

The SDK is shipped as a Debian package. Shared libraries and headers are installed under `/usr/local/`. Examples load inference plugins from `$CELANTUR_SDK_PREFIX/lib`, which defaults to `/usr/local/lib`. Set `CELANTUR_SDK_PREFIX` to another install tree (for example `/app/output`) when the SDK was not installed from the `.deb`.

See the [installation guide](https://doc.celantur.com/sdk/requirements-and-installation/installation) for setup instructions.

## Examples

Start with [onnx.cpp](onnx.cpp), then explore the other examples as needed.

| Example | What it demonstrates |
| --- | --- |
| [onnx.cpp](onnx.cpp) | Minimal CPU anonymisation with the ONNX inference engine, plus tuning inference settings such as thread count and optimisation level. |
| [presets.cpp](presets.cpp) | Switch processor presets from CommonParameters.h. Defaults to black fill of faces and license plates; pass another preset name to try it. |
| [openvino.cpp](openvino.cpp) | Compile and run a model with the OpenVINO CPU inference engine. |
| [tensorrt.cpp](tensorrt.cpp) | Compile and run a model on GPU with TensorRT, including precision and optimisation level. |
| [cuda.cpp](cuda.cpp) | Full GPU inference pipeline without copying image data back to the CPU. |
| [tracking.cpp](tracking.cpp) | Video processing with object tracking using a smaller model. |
| [jpeg.cpp](jpeg.cpp) | Full CPU workflow: JPEG decode/encode with EXIF preservation, detection visualisation, per-class counts, and metric serialisation. |

Shared paths, processor defaults, and the common OpenCV image-processing helper live in [`example_common.h`](example_common.h).

## Building

The easiest way to build the examples is with CMake:

```bash
mkdir -p build/
cmake -S . -B build/
cmake --build build/
```

If you receive the error
> By not providing "FindCppProcessing.cmake" in CMAKE_MODULE_PATH this
> project has asked CMake to find a package configuration file provided by
> "CppProcessing", but CMake did not find one.

... run:

```bash
cmake -S . -B build/ -DCppProcessing_DIR=/usr/local/lib/cmake
```

To link the SDK in your own project:

```cmake
find_package(CppProcessing REQUIRED CelanturSDK common-module)
target_link_libraries(YourExecutable PRIVATE CppProcessing::CelanturSDK CppProcessing::common-module)
```

If `find_package` fails, see [Troubleshooting](#troubleshooting).

## Running

### Assets

Copy the required files into `assets/`:

| File | Purpose |
| --- | --- |
| `license` | License file |
| `v11-static-fp32-medium-1280.onnx.enc` | Encrypted model (default in the examples) |
| `image.jpg` | Test image |
| `video.mp4` | Test video for `tracking.cpp` |

If you were given custom models, update the model path in [`example_common.h`](example_common.h) or in the relevant example source file.

### Executables

After building, run the examples from `build/`:

```bash
./onnx
./presets
./presets face-license-plate
./presets person-vehicle-fill
./jpeg
./openvino
# ...
```

`presets` writes `output/presets-<preset-name>.jpg`. With no argument it uses `face-license-plate-fill` (black faces and license plates). Other names: `face-license-plate`, `person-vehicle`, `person-vehicle-fill`, `detect-only`.

### SDK install path

`CELANTUR_SDK_PREFIX` selects where the examples load inference plugins from (`<prefix>/lib/libONNXInference.so` and the other engines). Leave it unset for a `.deb` install (`/usr/local`). For a local build:

```bash
export CELANTUR_SDK_PREFIX=/app/output
export LD_LIBRARY_PATH=$CELANTUR_SDK_PREFIX/lib:$LD_LIBRARY_PATH
./presets
```

If you get
> error while loading shared libraries: libprocessing.so: cannot open shared object file

... add the SDK library path. For a `.deb` install that is `/usr/local/lib`:

```bash
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib/
```

Alternatively, adjust the executable [runpath](https://blogs.oracle.com/solaris/post/changing-elf-runpaths-code-included).


## Additional settings

Logging defaults to `INFO`. To reduce verbosity:

```bash
export LOG_LEVEL=WARNING
```
