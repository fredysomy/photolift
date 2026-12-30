import Foundation
import Vision
import ImageIO
import CoreGraphics

// Helper for scanner/orientation.py. Uses macOS Vision entirely on-device.
// Usage: vision_orientation people|ocr <image> [<image> ...]
// Output: one compact JSON object per input image, one per line.

func visionOrientation(_ degrees: Int) -> CGImagePropertyOrientation {
    switch ((degrees % 360) + 360) % 360 {
    case 0: return .up
    case 90: return .right
    case 180: return .down
    default: return .left
    }
}

func loadImage(_ path: String, maxPixel: Int) -> CGImage? {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
    let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true,
        kCGImageSourceThumbnailMaxPixelSize: maxPixel,
        kCGImageSourceCreateThumbnailWithTransform: false,
        kCGImageSourceShouldCacheImmediately: true,
    ]
    return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
}

func emit(_ object: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: object, options: []),
          let text = String(data: data, encoding: .utf8) else {
        print("{\"error\":\"json-encode-failed\"}")
        return
    }
    print(text)
}

func peopleResult(path: String, image: CGImage) -> [String: Any] {
    let faceRequest = VNDetectFaceRectanglesRequest()
    let humanRequest = VNDetectHumanRectanglesRequest()
    humanRequest.upperBodyOnly = false
    let handler = VNImageRequestHandler(cgImage: image, orientation: .up, options: [:])
    do {
        try handler.perform([faceRequest, humanRequest])
        var faces: [[String: Any]] = []
        for face in (faceRequest.results ?? []) {
            var item: [String: Any] = [
                "conf": Double(face.confidence),
                "x": Double(face.boundingBox.origin.x),
                "y": Double(face.boundingBox.origin.y),
                "w": Double(face.boundingBox.width),
                "h": Double(face.boundingBox.height),
            ]
            if let roll = face.roll { item["roll"] = roll.doubleValue }
            if let yaw = face.yaw { item["yaw"] = yaw.doubleValue }
            faces.append(item)
        }
        var humans: [[String: Any]] = []
        for human in (humanRequest.results ?? []) {
            humans.append([
                "conf": Double(human.confidence),
                "x": Double(human.boundingBox.origin.x),
                "y": Double(human.boundingBox.origin.y),
                "w": Double(human.boundingBox.width),
                "h": Double(human.boundingBox.height),
            ])
        }
        return ["file": URL(fileURLWithPath: path).lastPathComponent, "faces": faces, "humans": humans]
    } catch {
        return ["file": URL(fileURLWithPath: path).lastPathComponent, "error": "\(error)"]
    }
}

func ocrResult(path: String, image: CGImage) -> [String: Any] {
    var orientations: [[String: Any]] = []
    for rotation in [0, 90, 180, 270] {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        request.automaticallyDetectsLanguage = true
        let handler = VNImageRequestHandler(
            cgImage: image,
            orientation: visionOrientation(rotation),
            options: [:]
        )
        var observations: [[String: Any]] = []
        do {
            try handler.perform([request])
            for observation in (request.results ?? []) {
                guard let candidate = observation.topCandidates(1).first else { continue }
                observations.append([
                    "text": candidate.string,
                    "confidence": Double(candidate.confidence),
                    "chars": candidate.string.count,
                    "box_w": Double(observation.boundingBox.width),
                    "box_h": Double(observation.boundingBox.height),
                ])
            }
        } catch {
            orientations.append(["rotation_cw": rotation, "error": "\(error)", "observations": []])
            continue
        }
        orientations.append(["rotation_cw": rotation, "observations": observations])
    }
    return ["file": URL(fileURLWithPath: path).lastPathComponent, "ocr": orientations]
}

let arguments = CommandLine.arguments
guard arguments.count >= 3, arguments[1] == "people" || arguments[1] == "ocr" else {
    fputs("usage: vision_orientation people|ocr <image> [<image> ...]\n", stderr)
    exit(2)
}
let mode = arguments[1]
for path in arguments.dropFirst(2) {
    autoreleasepool {
        guard let image = loadImage(path, maxPixel: mode == "ocr" ? 1700 : 1500) else {
            emit(["file": URL(fileURLWithPath: path).lastPathComponent, "error": "image-load-failed"])
            return
        }
        if mode == "people" {
            emit(peopleResult(path: path, image: image))
        } else {
            emit(ocrResult(path: path, image: image))
        }
    }
}
