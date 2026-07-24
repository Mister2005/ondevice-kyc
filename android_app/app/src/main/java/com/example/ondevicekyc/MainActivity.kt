package com.example.ondevicekyc

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.MediaStore
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import com.example.ondevicekyc.liveness.LivenessCaptureScreen
import com.example.ondevicekyc.theme.OnDeviceKYCTheme
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : ComponentActivity() {
    private var pipeline: MonolithicKYCPipeline? = null
    private var pipelineError: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Debug builds are only ever installed by a developer via adb, so
        // screenshots/screen-recording there are for testing, not a leak
        // risk; keep FLAG_SECURE for any non-debuggable (release) build.
        val isDebuggable = (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0
        if (!isDebuggable) {
            window.setFlags(
                android.view.WindowManager.LayoutParams.FLAG_SECURE,
                android.view.WindowManager.LayoutParams.FLAG_SECURE
            )
        }
        try {
            pipeline = MonolithicKYCPipeline(this)
        } catch (e: Exception) {
            pipelineError = "Failed to load KYC model: ${e.message}"
        }
        setContent {
            OnDeviceKYCTheme {
                Scaffold(
                    topBar = {
                        @OptIn(ExperimentalMaterial3Api::class)
                        TopAppBar(
                            title = { Text("On-Device KYC") },
                            colors = TopAppBarDefaults.topAppBarColors(
                                containerColor = MaterialTheme.colorScheme.primaryContainer,
                                titleContentColor = MaterialTheme.colorScheme.onPrimaryContainer
                            )
                        )
                    }
                ) { innerPadding ->
                    Surface(modifier = Modifier.fillMaxSize().padding(innerPadding), color = MaterialTheme.colorScheme.background) {
                        val p = pipeline
                        if (p != null) {
                            KYCScreen(p)
                        } else {
                            Text(
                                text = pipelineError ?: "KYC model unavailable.",
                                style = MaterialTheme.typography.bodyLarge,
                                modifier = Modifier.padding(24.dp)
                            )
                        }
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        pipeline?.close()
        File(cacheDir, "shared_images").deleteRecursively()
    }
}

fun createTempImageUri(context: Context): Uri {
    val file = File(context.cacheDir, "shared_images").apply { mkdirs() }
    val tempFile = File.createTempFile("camera_image", ".jpg", file)
    return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", tempFile)
}

fun loadBitmapFromUri(context: Context, uri: Uri): Bitmap? {
    return try {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = true
            }
        } else {
            @Suppress("DEPRECATION")
            MediaStore.Images.Media.getBitmap(context.contentResolver, uri)
        }
    } catch (e: Exception) {
        e.printStackTrace()
        null
    }
}

@Composable
fun KYCScreen(pipeline: MonolithicKYCPipeline) {
    val context = androidx.compose.ui.platform.LocalContext.current
    var resultText by remember { mutableStateOf("Select images to run KYC.") }
    var isRunning by remember { mutableStateOf(false) }
    val coroutineScope = rememberCoroutineScope()

    var docBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var selfieBitmap by remember { mutableStateOf<Bitmap?>(null) }
    var showLivenessCapture by remember { mutableStateOf(false) }

    var tempDocUri by remember { mutableStateOf<Uri?>(null) }

    var hasCameraPermission by remember {
        mutableStateOf(context.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
    }

    val cameraPermissionLauncher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        hasCameraPermission = granted
    }

    val docCameraLauncher = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { success ->
        if (success) {
            tempDocUri?.let { docBitmap = loadBitmapFromUri(context, it) }
        }
    }

    val docGalleryLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        uri?.let { docBitmap = loadBitmapFromUri(context, it) }
    }

    if (showLivenessCapture) {
        LivenessCaptureScreen(
            onCaptured = { bitmap ->
                selfieBitmap = bitmap
                showLivenessCapture = false
            },
            onCancelled = { showLivenessCapture = false }
        )
        return
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        // Document Section
        Card(
            modifier = Modifier.fillMaxWidth(),
            elevation = CardDefaults.cardElevation(defaultElevation = 4.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Column(
                modifier = Modifier.padding(16.dp).fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text("Document Image (Passport/Aadhaar)", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Spacer(modifier = Modifier.height(12.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { 
                        if (hasCameraPermission) {
                            val uri = createTempImageUri(context)
                            tempDocUri = uri
                            docCameraLauncher.launch(uri) 
                        } else {
                            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                        }
                    }, modifier = Modifier.weight(1f)) { Text("Camera") }
                    FilledTonalButton(onClick = { docGalleryLauncher.launch("image/*") }, modifier = Modifier.weight(1f)) { Text("Gallery") }
                }
                docBitmap?.let {
                    Spacer(modifier = Modifier.height(16.dp))
                    Image(
                        bitmap = it.asImageBitmap(), 
                        contentDescription = "Document", 
                        modifier = Modifier.height(200.dp).fillMaxWidth().clip(MaterialTheme.shapes.medium),
                        contentScale = ContentScale.Crop
                    )
                }
            }
        }

        // Selfie Section
        Card(
            modifier = Modifier.fillMaxWidth(),
            elevation = CardDefaults.cardElevation(defaultElevation = 4.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
        ) {
            Column(
                modifier = Modifier.padding(16.dp).fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text("Selfie Image (live liveness check)", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
                Spacer(modifier = Modifier.height(12.dp))
                // Selfies must come from a live challenge-response capture, never a
                // still photo or gallery pick -- that's what actually distinguishes
                // a real person from a print/replay/AI-generated image.
                Button(onClick = {
                    if (hasCameraPermission) {
                        showLivenessCapture = true
                    } else {
                        cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
                    }
                }, modifier = Modifier.fillMaxWidth()) { Text("Start Liveness Check") }
                selfieBitmap?.let {
                    Spacer(modifier = Modifier.height(16.dp))
                    Image(
                        bitmap = it.asImageBitmap(), 
                        contentDescription = "Selfie", 
                        modifier = Modifier.size(200.dp).clip(MaterialTheme.shapes.medium),
                        contentScale = ContentScale.Crop
                    )
                }
            }
        }

        if (isRunning) {
            CircularProgressIndicator(modifier = Modifier.padding(16.dp))
        } else {
            Button(
                onClick = {
                    if (docBitmap == null || selfieBitmap == null) {
                        resultText = "Please select both images first!"
                        return@Button
                    }
                    isRunning = true
                    resultText = "Running inference..."
                    coroutineScope.launch {
                        try {
                            val result = withContext(Dispatchers.Default) {
                                pipeline.runKYC(docBitmap!!, selfieBitmap!!)
                            }
                            
                            val docClasses = arrayOf("ID_CARD", "PASSPORT", "NOT_A_DOCUMENT")
                            val maxIdx = result.docClassProbs.indices.maxByOrNull { result.docClassProbs[it] } ?: -1
                            val predictedDoc = if (maxIdx != -1) docClasses[maxIdx] else "ERROR"

                            val riskIdx = result.riskScores.indices.maxByOrNull { result.riskScores[it] } ?: -1
                            val riskLabel = arrayOf("PASS", "REVIEW", "FAIL").getOrElse(riskIdx) { "UNKNOWN" }

                            resultText = buildString {
                                appendLine("Document Type: $predictedDoc")
                                appendLine("Risk Category: $riskLabel")
                                appendLine()
                                appendLine("Face found: ${result.faceFound}")
                                appendLine("Liveness: %.3f".format(result.livenessScore))
                                appendLine("Face match: %.3f".format(result.matchScore))
                                appendLine("Tamper: %.3f".format(result.tamperScore))
                                appendLine("Doc confidence: %.3f".format(result.docConfidence))
                            }
                        } catch (e: Exception) {
                            resultText = "Error: ${e.message}"
                        } finally {
                            isRunning = false
                            // KYC images are sensitive; remove them from cache immediately.
                            File(context.cacheDir, "shared_images").listFiles()?.forEach { it.delete() }
                        }
                    }
                },
                enabled = docBitmap != null && selfieBitmap != null,
                modifier = Modifier.fillMaxWidth().height(56.dp)
            ) {
                Text("Run KYC Test", fontSize = MaterialTheme.typography.titleMedium.fontSize)
            }
        }

        Card(
            modifier = Modifier.fillMaxWidth().padding(top = 16.dp),
            colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.secondaryContainer)
        ) {
            Text(
                text = resultText, 
                style = MaterialTheme.typography.bodyLarge,
                modifier = Modifier.padding(16.dp),
                color = MaterialTheme.colorScheme.onSecondaryContainer
            )
        }
    }
}
