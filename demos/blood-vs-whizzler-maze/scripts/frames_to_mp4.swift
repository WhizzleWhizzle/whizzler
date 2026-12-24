import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

guard CommandLine.arguments.count >= 4 else {
    fputs("Usage: swift frames_to_mp4.swift <frames_dir> <output_mp4> <fps>\n", stderr)
    exit(1)
}

let framesDir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let outputURL = URL(fileURLWithPath: CommandLine.arguments[2])
let fps = Int32(CommandLine.arguments[3]) ?? 60

let fm = FileManager.default
let files = try fm.contentsOfDirectory(at: framesDir, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension.lowercased() == "png" || $0.pathExtension.lowercased() == "jpg" }
    .sorted { $0.lastPathComponent < $1.lastPathComponent }

guard let firstURL = files.first,
      let firstSrc = CGImageSourceCreateWithURL(firstURL as CFURL, nil),
      let firstImg = CGImageSourceCreateImageAtIndex(firstSrc, 0, nil) else {
    fputs("No readable frames found in \(framesDir.path)\n", stderr)
    exit(1)
}

let width = firstImg.width
let height = firstImg.height
print("Encoding \(files.count) frames (\(width)x\(height) @ \(fps)fps) -> \(outputURL.path)")

if fm.fileExists(atPath: outputURL.path) {
    try fm.removeItem(at: outputURL)
}

let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mp4)
writer.shouldOptimizeForNetworkUse = true

let videoSettings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: width,
    AVVideoHeightKey: height,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 16_000_000,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        AVVideoMaxKeyFrameIntervalKey: Int(fps),
        AVVideoExpectedSourceFrameRateKey: Int(fps),
        AVVideoAllowFrameReorderingKey: true,
    ],
]

let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
input.expectsMediaDataInRealTime = false

let pixelAttrs: [String: Any] = [
    kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
    kCVPixelBufferWidthKey as String: width,
    kCVPixelBufferHeightKey as String: height,
    kCVPixelBufferCGImageCompatibilityKey as String: true,
    kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
]

let adaptor = AVAssetWriterInputPixelBufferAdaptor(
    assetWriterInput: input,
    sourcePixelBufferAttributes: pixelAttrs
)

guard writer.canAdd(input) else {
    fputs("Cannot add AVAssetWriterInput\n", stderr)
    exit(1)
}
writer.add(input)

guard writer.startWriting() else {
    fputs("Failed to start writing: \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
    exit(1)
}
writer.startSession(atSourceTime: .zero)

let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
let bitmapInfo = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue

guard let pool = adaptor.pixelBufferPool else {
    fputs("Pixel buffer pool unavailable\n", stderr)
    exit(1)
}

for (index, fileURL) in files.enumerated() {
    autoreleasepool {
        while !input.isReadyForMoreMediaData {
            Thread.sleep(forTimeInterval: 0.002)
        }
        guard let src = CGImageSourceCreateWithURL(fileURL as CFURL, nil),
              let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            fputs("Failed to decode frame \(fileURL.lastPathComponent)\n", stderr)
            exit(1)
        }

        var pbOpt: CVPixelBuffer?
        let status = CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &pbOpt)
        guard status == kCVReturnSuccess, let pb = pbOpt else {
            fputs("Failed to allocate pixel buffer (\(status))\n", stderr)
            exit(1)
        }

        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }

        guard let baseAddr = CVPixelBufferGetBaseAddress(pb) else {
            fputs("Null pixel buffer base address\n", stderr)
            exit(1)
        }
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pb)
        guard let ctx = CGContext(
            data: baseAddr,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: bytesPerRow,
            space: colorSpace,
            bitmapInfo: bitmapInfo
        ) else {
            fputs("Failed to create CGContext\n", stderr)
            exit(1)
        }

        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        let pts = CMTime(value: Int64(index), timescale: fps)
        if !adaptor.append(pb, withPresentationTime: pts) {
            fputs("Failed to append frame \(index): \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
            exit(1)
        }
    }
}

input.markAsFinished()
let sem = DispatchSemaphore(value: 0)
writer.finishWriting {
    sem.signal()
}
sem.wait()

if writer.status != .completed {
    fputs("Writer finished with status \(writer.status.rawValue): \(writer.error?.localizedDescription ?? "unknown")\n", stderr)
    exit(1)
}

let attrs = try fm.attributesOfItem(atPath: outputURL.path)
let sizeBytes = (attrs[.size] as? NSNumber)?.intValue ?? 0
let durationSec = Double(files.count) / Double(fps)
print(String(format: "Done: %.2f s, %.2f MB -> %@", durationSec, Double(sizeBytes) / 1_048_576.0, outputURL.path))
