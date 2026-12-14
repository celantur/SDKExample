#include "CelanturDetection.h"
#include "CelanturSDKInterface.h"
#include "CommonParameters.h"
#include "example_common.h"
#include <opencv2/opencv.hpp>

/**
    The purpose of this example is to show how to configure the processor with a named processing
    preset from CommonParameters.h, using the ONNX inference engine.

    By default faces and license plates are replaced with solid black (face-license-plate-fill).
    Pass another preset name as the first argument to try it without editing this file:

      ./presets                         black fill of faces and license plates
      ./presets face-license-plate      blur of faces and license plates
      ./presets person-vehicle          segmentation blur of persons and vehicles
      ./presets person-vehicle-fill     black fill of persons and vehicles
      ./presets detect-only             detections only, no anonymisation

    The same presets are available as constants in CommonParameters.h:
    FACE_LICENSE_PLATE_FILL_CONFIG, FACE_LICENSE_PLATE_PROCESSING_CONFIG,
    PERSON_VEHICLE_PROCESSING_CONFIG, PERSON_VEHICLE_FILL_CONFIG and DETECT_ONLY_CONFIG.
 */

int main(int argc, char** argv) {
    // Default is the blackening preset. Override with the first command-line argument.
    const std::string preset_name = argc > 1 ? argv[1] : "face-license-plate-fill";

    // Shared tiling, swapRB, ROI and thresholds. The per-type config below replaces the one
    // set inside make_processor_params.
    celantur::ProcessorParams params = example::make_processor_params(example::onnx_plugin());

    // Equivalent constant assignment (no string lookup):
    // params.per_type_processing_config = celantur::FACE_LICENSE_PLATE_FILL_CONFIG;
    params.per_type_processing_config = celantur::processing_config_by_name(preset_name);
    std::cout << "Using processing preset " << preset_name << std::endl;
    std::cout << "Looking for license at " << example::license_file << std::endl;

    CelanturSDK::Processor processor(params, example::license_file);

    // Load the ONNX model. Should be provided by Celantur.
    std::cout << "load model from " << example::onnx_file_path << std::endl;
    celantur::InferenceEnginePluginSettings settings = processor.get_inference_settings(example::onnx_file_path);
    processor.load_inference_model(settings);

    std::cout << "loading image from " << example::image_path << std::endl;
    cv::Mat image = cv::imread(example::image_path);

    processor.process(image);
    cv::Mat out = processor.get_result();
    std::vector<celantur::CelanturDetection> detections = processor.get_detections();

    for (const celantur::CelanturDetection& detection : detections) {
        std::cout << "Detected " << detection.class_name << std::endl;
    }

    const std::string output_name = "presets-" + preset_name + ".jpg";
    const std::filesystem::path out_image_path = example::output_file(output_name);
    std::cout << "saving result to " << out_image_path << std::endl;
    cv::imwrite(out_image_path, out);

    return 0;
}
