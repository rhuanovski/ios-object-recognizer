import SwiftUI
import AVFoundation
import Vision
import CoreML

// MARK: - Public Types

/// A single detection result (object or classification)
struct Detection: Identifiable, Hashable {
    let id = UUID()
    let label: String
    let confidence: Float
    /// Normalized [0,1] bounding box in Vision coordinates (origin at bottom-left). If nil, it's a pure classification.
    let boundingBox: CGRect?
}

// MARK: - Model Provider

enum ModelProvider {
    /// Xcode compiles the bundled .mlpackage into this .mlmodelc resource.
    static let modelResourceName: String? = "PessoaCelularCadernoGarrafa"

    /// Tries to load a VNCoreMLModel from the main bundle.
    /// If not found, returns nil and the app will show camera preview without inference.
    static func makeVisionModel() -> VNCoreMLModel? {
        // 1) Try explicit name if provided
        if let name = modelResourceName,
           let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc"),
           let mlModel = try? MLModel(contentsOf: url) {
            return try? VNCoreMLModel(for: mlModel)
        }
        // 2) Try to discover any .mlmodelc in bundle (first match)
        if let resourceURL = Bundle.main.resourceURL,
           let contents = try? FileManager.default.contentsOfDirectory(at: resourceURL, includingPropertiesForKeys: nil) {
            if let anyModelURL = contents.first(where: { $0.pathExtension == "mlmodelc" }),
               let mlModel = try? MLModel(contentsOf: anyModelURL) {
                return try? VNCoreMLModel(for: mlModel)
            }
        }
        return nil
    }
}

// MARK: - Live Object Recognizer (Camera + Vision)

@MainActor
final class LiveObjectRecognizer: NSObject, ObservableObject {
    // Published outputs
    @Published var detections: [Detection] = []            // Objects with boxes
    @Published var classifications: [Detection] = []       // Top-N classifications
    @Published var isRunning: Bool = false
    @Published var showBoxes: Bool = true
    @Published var showLabels: Bool = true
    @Published var confidenceThreshold: Float = 0.5
    @Published var modelLoaded: Bool = false

    @Published var showDebug: Bool = false
    @Published var debugSaliency: CGImage?
    @Published var debugContours: VNContoursObservation?

    // Camera
    let session = AVCaptureSession()
    private let videoOutput = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "camera.session.queue")
    private let visionQueue = DispatchQueue(label: "vision.inference.queue")
    private var permissionGranted = false
    private weak var previewLayerRef: AVCaptureVideoPreviewLayer?

    private let ciContext = CIContext()
    private var frameIndex = 0
    private let debugEveryN = 2

    // Vision
    private var request: VNCoreMLRequest?
    private var visionModel: VNCoreMLModel?
    private var processingSemaphore = DispatchSemaphore(value: 1)
    private var lastProcessTime: CFAbsoluteTime = 0
    private let targetFPS: Double = 12 // throttle inference

    // Focus support
    private var videoDevice: AVCaptureDevice?

    override init() {
        super.init()
        prepare()
    }

    private func prepare() {
        checkPermission()
        sessionQueue.async { [weak self] in
            guard let self else { return }
            // Tudo que é MainActor (configureSession/Vision) roda aqui dentro:
            Task { @MainActor in
                self.configureSession()
                self.configureVision()
            }
        }
    }

    func start() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            Task { @MainActor in
                guard self.permissionGranted else { return }
                guard !self.session.isRunning else { self.isRunning = true; return }
                self.session.startRunning()
                self.isRunning = true
            }
        }
    }

    func stop() {
        sessionQueue.async { [weak self] in
            guard let self else { return }
            Task { @MainActor in
                guard self.session.isRunning else { self.isRunning = false; return }
                self.session.stopRunning()
                self.isRunning = false
            }
        }
    }

    // MARK: Camera Permission
    private func checkPermission() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            permissionGranted = true
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                Task { @MainActor in
                    self?.permissionGranted = granted
                }
            }
        default:
            permissionGranted = false
        }
    }


    // MARK: Session Setup
    private func configureSession() {
        session.beginConfiguration()
        session.sessionPreset = .high

        // Input
        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            print("⚠️ Não foi possível criar input de câmera.")
            session.commitConfiguration()
            return
        }
        session.addInput(input)
        videoDevice = device

        // Output
        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        videoOutput.setSampleBufferDelegate(self, queue: visionQueue)
        guard session.canAddOutput(videoOutput) else {
            print("⚠️ Não foi possível adicionar video output.")
            session.commitConfiguration()
            return
        }
        session.addOutput(videoOutput)

        // Align orientation
        if #available(iOS 17.0, *) {
            videoOutput.connections.first?.videoRotationAngle = 90
        } else {
            videoOutput.connections.first?.videoOrientation = .portrait
        }
        session.commitConfiguration()
    }

    // MARK: Vision Setup
    private func configureVision() {
        if let model = ModelProvider.makeVisionModel() {
            self.visionModel = model
            self.modelLoaded = true
            // Using an object/classification-agnostic request handler
            let request = VNCoreMLRequest(model: model) { [weak self] request, _ in
                self?.handleVisionResults(request.results)
            }
            request.imageCropAndScaleOption = .centerCrop
            self.request = request
        } else {
            self.modelLoaded = false
            self.request = nil
        }
    }

    private func handleVisionResults(_ results: [Any]?) {
        guard let results else { return }

        // Object detection path
        if let objects = results as? [VNRecognizedObjectObservation], !objects.isEmpty {
            let filtered = objects.compactMap { obs -> Detection? in
                guard let top = obs.labels.first, top.confidence >= confidenceThreshold else { return nil }
                return Detection(label: top.identifier, confidence: top.confidence, boundingBox: obs.boundingBox)
            }
            DispatchQueue.main.async {
                self.detections = filtered
                self.classifications = []
            }
            return
        }

        // Classification path
        if let classes = results as? [VNClassificationObservation], !classes.isEmpty {
            let topN = classes.prefix(3).filter { $0.confidence >= confidenceThreshold }.map {
                Detection(label: $0.identifier, confidence: $0.confidence, boundingBox: nil)
            }
            DispatchQueue.main.async {
                self.classifications = topN
                self.detections = []
            }
            return
        }

        // No results
        DispatchQueue.main.async {
            self.detections = []
            self.classifications = []
        }
    }

    // MARK: Tap to Focus/Exposure
    func focus(at point: CGPoint) {
        guard let device = videoDevice else { return }
        do {
            try device.lockForConfiguration()
            if device.isFocusPointOfInterestSupported {
                device.focusPointOfInterest = point
                device.focusMode = .continuousAutoFocus
            }
            if device.isExposurePointOfInterestSupported {
                device.exposurePointOfInterest = point
                device.exposureMode = .continuousAutoExposure
            }
            device.unlockForConfiguration()
        } catch {
            print("⚠️ Focus config error: \(error)")
        }
    }
    private func runDebug(on pixelBuffer: CVPixelBuffer, orientation: CGImagePropertyOrientation) {
        // 1) Saliency
        let saliencyReq = VNGenerateAttentionBasedSaliencyImageRequest()
        // 2) Contornos (ajuste contraste se quiser mais/menos linhas)
        let contoursReq = VNDetectContoursRequest()
        contoursReq.contrastAdjustment = 1.0
        contoursReq.detectsDarkOnLight = true

        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer,
                                            orientation: orientation, options: [:])
        do {
            try handler.perform([saliencyReq, contoursReq])

            // Saliency -> CGImage
            if let obs = saliencyReq.results?.first as? VNSaliencyImageObservation {
                let pb = obs.pixelBuffer
                let ci = CIImage(cvPixelBuffer: pb)
                if let cg = ciContext.createCGImage(ci, from: ci.extent) {
                    DispatchQueue.main.async { self.debugSaliency = cg }
                }
            }

            // Contornos
            if let obs = contoursReq.results?.first as? VNContoursObservation {
                DispatchQueue.main.async { self.debugContours = obs }
            }
        } catch {
            // não mata o app — apenas loga
            print("⚠️ Debug Vision error: \(error)")
        }
    }

}

// MARK: - AVCaptureVideoDataOutputSampleBufferDelegate

extension LiveObjectRecognizer: @preconcurrency AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        // Throttle to targetFPS
        let now = CFAbsoluteTimeGetCurrent()
        let minDelta = 1.0 / targetFPS
        if now - lastProcessTime < minDelta { return }
        lastProcessTime = now

        guard processingSemaphore.wait(timeout: .now()) == .success else { return }
        defer { processingSemaphore.signal() }

        guard modelLoaded, let request = self.request else {
            // No model yet — just preview
            return
        }

        var options: [VNImageOption: Any] = [:]
        if let camData = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) {
            options[.cameraIntrinsics] = camData
        }

        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let orientation: CGImagePropertyOrientation = .right
        if showDebug {
            frameIndex &+= 1
            if frameIndex % debugEveryN == 0 {
                runDebug(on: pixelBuffer, orientation: orientation)
            }
        }
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: options)
        do {
            try handler.perform([request])
        } catch {
            print("⚠️ Vision error: \(error)")
        }
    }

}

// MARK: - Camera Preview (UIKit bridge)

struct CameraPreview: UIViewRepresentable {
    @ObservedObject var recognizer: LiveObjectRecognizer

    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.videoPreviewLayer.session = recognizer.session
        v.videoPreviewLayer.videoGravity = .resizeAspectFill

        // Tap to focus
        let tap = UITapGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.handleTap(_:)))
        v.addGestureRecognizer(tap)
        return v
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {
        // Nothing to update continuously.
    }

    func makeCoordinator() -> Coordinator { Coordinator(recognizer: recognizer) }

    final class Coordinator: NSObject {
        let recognizer: LiveObjectRecognizer
        init(recognizer: LiveObjectRecognizer) { self.recognizer = recognizer }

        @objc func handleTap(_ gesture: UITapGestureRecognizer) {
            let view = gesture.view!
            let point = gesture.location(in: view)
            // Convert to camera coordinates (0..1) where (0,0) is top-left in preview layer
            if let layer = (view as? PreviewView)?.videoPreviewLayer {
                let devicePoint = layer.captureDevicePointConverted(fromLayerPoint: point)
                Task { await recognizer.focus(at: devicePoint) }
            }
        }
    }
}

final class PreviewView: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var videoPreviewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
}

// MARK: - Overlay Views

struct DetectionsOverlay: View {
    let detections: [Detection]
    let showLabels: Bool

    var body: some View {
        GeometryReader { geo in
            ZStack {
                ForEach(detections) { det in
                    if let box = det.boundingBox {
                        let rect = convert(bbox: box, in: geo.size)
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(lineWidth: 2)
                            .frame(width: rect.width, height: rect.height)
                            .position(x: rect.midX, y: rect.midY)
                            .overlay(alignment: .topLeading) {
                                if showLabels {
                                    LabelView(text: "\(det.label) \(formatPercent(det.confidence))")
                                        .offset(x: rect.minX - rect.midX + 8, y: rect.minY - rect.midY - 24)
                                }
                            }
                            .accessibilityLabel("\(det.label), \(Int(det.confidence * 100)) por cento")
                    }
                }
            }
        }
        .allowsHitTesting(false)
    }

    private func convert(bbox: CGRect, in size: CGSize) -> CGRect {
        // VN bbox: origin bottom-left, normalized. Convert to UIKit coords (top-left origin)
        let w = bbox.width * size.width
        let h = bbox.height * size.height
        let x = bbox.minX * size.width
        let y = (1 - bbox.maxY) * size.height
        return CGRect(x: x, y: y, width: w, height: h)
    }
}

struct LabelView: View {
    let text: String
    var body: some View {
        Text(text)
            .font(.caption.bold())
            .padding(.horizontal, 8).padding(.vertical, 4)
            .background(.ultraThinMaterial, in: Capsule())
    }
}

struct ClassificationsBar: View {
    let items: [Detection]

    var body: some View {
        HStack(spacing: 12) {
            ForEach(items) { det in
                VStack(alignment: .leading, spacing: 2) {
                    Text(det.label).font(.subheadline.weight(.semibold))
                    Text("\(formatPercent(det.confidence))")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(8)
                .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
            }
            Spacer(minLength: 0)
        }
        .padding(12)
    }
}

// Overlay do heatmap de saliência
struct SaliencyOverlay: View {
    let cgImage: CGImage
    var body: some View {
        GeometryReader { geo in
            Image(decorative: cgImage, scale: 1.0, orientation: .up)
                .resizable()
                .scaledToFill()
                .frame(width: geo.size.width, height: geo.size.height)
                .clipped()
                .blendMode(.plusLighter)
                .opacity(0.45)
                .allowsHitTesting(false)
        }
    }
}

// Overlay de contornos (desenha paths normalizados em [0,1])
struct ContoursOverlayView: View {
    let observation: VNContoursObservation

    private func transform(for size: CGSize) -> CGAffineTransform {
        // Vision: origem bottom-left | UIKit/SwiftUI: top-left
        var t = CGAffineTransform.identity
        t = t.scaledBy(x: size.width, y: size.height)  // normalizado -> pixels
        t = t.scaledBy(x: 1, y: -1)                    // flip vertical
        t = t.translatedBy(x: 0, y: -size.height)      // alinhar topo
        return t
    }

    var body: some View {
        GeometryReader { geo in
            let T = transform(for: geo.size)

            Canvas { ctx, _ in
                let stroke = StrokeStyle(lineWidth: 1, lineCap: .round, lineJoin: .round)

                for i in 0..<observation.contourCount {
                    // `contour(at:)` pode lançar → use try?
                    guard let contour = try? observation.contour(at: i) else { continue }
                    let raw: CGPath = contour.normalizedPath

                    // aplica a matriz diretamente no Path do SwiftUI
                    let p = Path(raw).applying(T)
                    ctx.stroke(p, with: .color(.yellow), style: stroke)
                }
            }
            .allowsHitTesting(false)
        }
    }
}



// MARK: - ContentView (SwiftUI)

struct ContentView: View {
    @StateObject private var recognizer = LiveObjectRecognizer()

    var body: some View {
        ZStack {
            // Camera preview
            CameraPreview(recognizer: recognizer)
                .ignoresSafeArea()

            // Overlays
            VStack {
                // Top bar: model status + classifications
                VStack(alignment: .leading, spacing: 8) {
                    if !recognizer.modelLoaded {
                        HStack(spacing: 8) {
                            Image(systemName: "exclamationmark.triangle.fill")
                            Text("Modelo ML não encontrado. A pré-visualização da câmera está ativa enquanto você adiciona o modelo ao projeto.")
                        }
                        .font(.footnote)
                        .padding(10)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                        .padding(.horizontal)
                        .padding(.top, 12)
                    }

                    if !recognizer.classifications.isEmpty {
                        ClassificationsBar(items: recognizer.classifications)
                    }
                }
                Spacer()
            }
            // DEBUG overlays
            if recognizer.showDebug {
                if let heat = recognizer.debugSaliency {
                    SaliencyOverlay(cgImage: heat).ignoresSafeArea()
                }
                if let contours = recognizer.debugContours {
                    ContoursOverlayView(observation: contours).ignoresSafeArea()
                }
            }

            if recognizer.showBoxes {
                DetectionsOverlay(detections: recognizer.detections, showLabels: recognizer.showLabels)
                    .ignoresSafeArea()
            }

            // Bottom controls
            VStack {
                Spacer()
                ControlBar(recognizer: recognizer)
            }
        }
        .onAppear { recognizer.start() }
        .onDisappear { recognizer.stop() }
        .statusBarHidden(true)
        .toolbar(.hidden, for: .navigationBar)
        .preferredColorScheme(.dark) // looks great on camera preview; remove if undesired
    }
}

struct ControlBar: View {
    @ObservedObject var recognizer: LiveObjectRecognizer

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Toggle(isOn: $recognizer.showBoxes) { Text("Caixas") }
                    .toggleStyle(.switch)
                Toggle(isOn: $recognizer.showLabels) { Text("Rótulos") }
                    .toggleStyle(.switch)
                Toggle(isOn: $recognizer.showDebug) { Text("Debug") }
                    .toggleStyle(.switch)
                Spacer()
            }
            .padding(.horizontal)

            HStack(spacing: 16) {
                Image(systemName: recognizer.isRunning ? "pause.fill" : "play.fill")
                    .font(.title2)
                    .padding(12)
                    .background(.ultraThinMaterial, in: Circle())
                    .onTapGesture { recognizer.isRunning ? recognizer.stop() : recognizer.start() }

                VStack(alignment: .leading) {
                    Text("Confiança mínima")
                        .font(.caption).foregroundStyle(.secondary)
                    Slider(value: Binding(get: {
                        Double(recognizer.confidenceThreshold)
                    }, set: { recognizer.confidenceThreshold = Float($0) }), in: 0.1...0.95)
                }
            }
            .padding(12)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 16))
            .padding(.bottom, 24)
            .padding(.horizontal)
        }
    }
}

// MARK: - Preview

#Preview {
    ContentView()
}


// Utilitário: garante exibição de 0–100%
func formatPercent(_ c: Float) -> String {
    let clamped = max(0, min(1, Double(c)))
    return String(format: "%.0f%%", clamped * 100)
}
