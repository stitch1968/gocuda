param(
	[ValidateRange(1024, 65535)]
	[int]$Port = 55321,
	[switch]$SkipVerify
)

$ErrorActionPreference = 'Stop'
$wrapper = Join-Path $PSScriptRoot 'run_hardware_mode.ps1'
$cudaPath = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1' }
$sanitizer = Join-Path $cudaPath 'compute-sanitizer\compute-sanitizer.exe'
if (-not (Test-Path -LiteralPath $sanitizer -PathType Leaf)) {
	throw "Compute Sanitizer not found: $sanitizer"
}

$directory = Join-Path ([System.IO.Path]::GetTempPath()) ("gocuda-sanitizer-" + [guid]::NewGuid().ToString('N'))
$simple = Join-Path $directory 'simple.exe'
$scan = Join-Path $directory 'scan.exe'
$originalRequireNative = $env:GOCUDA_REQUIRE_NATIVE_TEST
New-Item -ItemType Directory -Path $directory -ErrorAction Stop | Out-Null
try {
	$env:GOCUDA_REQUIRE_NATIVE_TEST = '1'
	& $wrapper -SkipVerify:$SkipVerify -Command @('go', 'test', '-c', '-tags', 'cuda', '-o', $simple, '.\tests')
	if ($LASTEXITCODE -ne 0) { throw "Compiling simple tests failed with exit code $LASTEXITCODE" }
	& $wrapper -SkipVerify -Command @('go', 'test', '-c', '-tags', 'cuda', '-o', $scan, '.\libraries')
	if ($LASTEXITCODE -ne 0) { throw "Compiling scan tests failed with exit code $LASTEXITCODE" }

	$cases = @(
		@{ Executable = $simple; Selector = '^TestSimpleNativeOperations$'; Pass = '--- PASS: TestSimpleNativeOperations ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUHierarchicalScan$/^pipeline$'; Pass = '--- PASS: TestNativeThrustGPUHierarchicalScan/pipeline ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUFloat64Operations$'; Pass = '--- PASS: TestNativeThrustGPUFloat64Operations ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUSumFloat64$'; Pass = '--- PASS: TestNativeThrustGPUSumFloat64 ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUMatchingFloat64$'; Pass = '--- PASS: TestNativeThrustGPUMatchingFloat64 ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUArgExtremesFloat64$'; Pass = '--- PASS: TestNativeThrustGPUArgExtremesFloat64 ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUFloat64Scan$'; Pass = '--- PASS: TestNativeThrustGPUFloat64Scan ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUSortFloat64$'; Pass = '--- PASS: TestNativeThrustGPUSortFloat64 ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUFloat64SelectionAndPartition$'; Pass = '--- PASS: TestNativeThrustGPUFloat64SelectionAndPartition ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUUniqueFloat64$'; Pass = '--- PASS: TestNativeThrustGPUUniqueFloat64 ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictUniqueUsesNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictUniqueUsesNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictFindAndCountUseNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictFindAndCountUseNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictFillAndGenerateUseNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictFillAndGenerateUseNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictBinaryTransformsUseNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictBinaryTransformsUseNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictUnaryTransformsUseNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictUnaryTransformsUseNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictSortUsesNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictSortUsesNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictSortByKeyUsesNativeStableDevicePath$'; Pass = '--- PASS: TestThrustStrictSortByKeyUsesNativeStableDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictNativeAlgorithmsRunConcurrently$'; Pass = '--- PASS: TestThrustStrictNativeAlgorithmsRunConcurrently ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictScansUseNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictScansUseNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictReduceUsesNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictReduceUsesNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictMinMaxElementUseNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictMinMaxElementUseNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictPredicateAlgorithmsUseNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictPredicateAlgorithmsUseNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictMergeUsesNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictMergeUsesNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictSetUnionUsesNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictSetUnionUsesNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestThrustStrictSetIntersectionUsesNativeDevicePath$'; Pass = '--- PASS: TestThrustStrictSetIntersectionUsesNativeDevicePath ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUTransformDivide$'; Pass = '--- PASS: TestNativeThrustGPUTransformDivide ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUTransformScale$'; Pass = '--- PASS: TestNativeThrustGPUTransformScale ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUTransformAffine$'; Pass = '--- PASS: TestNativeThrustGPUTransformAffine ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUTransformClamp$'; Pass = '--- PASS: TestNativeThrustGPUTransformClamp ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUTransformSignBits$'; Pass = '--- PASS: TestNativeThrustGPUTransformSignBits ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUFillSequence$'; Pass = '--- PASS: TestNativeThrustGPUFillSequence ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUSumBlockReduction$'; Pass = '--- PASS: TestNativeThrustGPUSumBlockReduction ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUArgExtremes$'; Pass = '--- PASS: TestNativeThrustGPUArgExtremes ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUMatching$'; Pass = '--- PASS: TestNativeThrustGPUMatching ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUSort$'; Pass = '--- PASS: TestNativeThrustGPUSort ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUSelectionAndPartition$'; Pass = '--- PASS: TestNativeThrustGPUSelectionAndPartition ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUUniqueFloat32$'; Pass = '--- PASS: TestNativeThrustGPUUniqueFloat32 ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUFlagScanBoundaries$/^2049$'; Pass = '--- PASS: TestNativeThrustGPUFlagScanBoundaries/2049 ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUSortedSets$'; Pass = '--- PASS: TestNativeThrustGPUSortedSets ' },
		@{ Executable = $scan; Selector = '^TestNativeThrustGPUSetUnionUint32$'; Pass = '--- PASS: TestNativeThrustGPUSetUnionUint32 ' },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeAsyncPipeline$'; Pass = '--- PASS: TestCuDSSNativeAsyncPipeline ' },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeAsyncFloat32Pipeline$'; Pass = '--- PASS: TestCuDSSNativeAsyncFloat32Pipeline ' },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeFactorizationDeviceErrorRecovery$'; Pass = '--- PASS: TestCuDSSNativeFactorizationDeviceErrorRecovery ' },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeTriangularSymmetricCSR$'; Pass = '--- PASS: TestCuDSSNativeTriangularSymmetricCSR ' },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeInitializeValuesAfterMatrixCreation$'; Pass = '--- PASS: TestCuDSSNativeInitializeValuesAfterMatrixCreation ' },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeMixedValueGather$'; Pass = '--- PASS: TestCuDSSNativeMixedValueGather ' },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeMixedSymmetricCSR$'; Pass = '--- PASS: TestCuDSSNativeMixedSymmetricCSR '; Tools = @('memcheck', 'initcheck', 'synccheck') },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeMixedSymmetricRefactor$'; Pass = '--- PASS: TestCuDSSNativeMixedSymmetricRefactor '; Tools = @('memcheck', 'initcheck', 'synccheck') },
		@{ Executable = $scan; Selector = '^TestCuDSSNativeAsyncWithoutDiagnostics$'; Pass = '--- PASS: TestCuDSSNativeAsyncWithoutDiagnostics '; Tools = @('memcheck', 'initcheck', 'synccheck') },
		@{ Executable = $scan; Selector = '^TestCuTensorNativeStridedOperations$'; Pass = '--- PASS: TestCuTensorNativeStridedOperations ' },
		@{ Executable = $scan; Selector = '^TestCuTensorNativeAsyncPipeline$'; Pass = '--- PASS: TestCuTensorNativeAsyncPipeline ' }
		@{ Executable = $scan; Selector = '^TestNVJPEGNativeEncoderNumerical$'; Pass = '--- PASS: TestNVJPEGNativeEncoderNumerical '; Tools = @('memcheck', 'initcheck', 'synccheck') }
		@{ Executable = $scan; Selector = '^TestNVJPEGNativeEncodeOptions$'; Pass = '--- PASS: TestNVJPEGNativeEncodeOptions '; Tools = @('memcheck', 'initcheck', 'synccheck') }
		@{ Executable = $scan; Selector = '^TestNVJPEG2000NativeEncodeProbeDecode$'; Pass = '--- PASS: TestNVJPEG2000NativeEncodeProbeDecode '; Tools = @('memcheck', 'synccheck', 'racecheck') }
		@{ Executable = $scan; Selector = '^TestNVJPEG2000NativeLosslessNumerical$'; Pass = '--- PASS: TestNVJPEG2000NativeLosslessNumerical '; Tools = @('memcheck', 'synccheck', 'racecheck') }
	)
	foreach ($case in $cases) {
		$tools = if ($case.ContainsKey('Tools')) { $case.Tools } else { @('memcheck', 'initcheck', 'synccheck', 'racecheck') }
		foreach ($tool in $tools) {
			$command = @(
				$sanitizer, '--tool', $tool, '--target-processes', 'application-only',
				'--port', "$Port", '--launch-timeout', '15', '--error-exitcode', '99', '--kill',
				$case.Executable, '-test.v', '-test.run', $case.Selector, '-test.count=1', '-test.timeout=2m'
			)
			& $wrapper -SkipVerify -Command $command | Tee-Object -Variable output | Out-Host
			if ($LASTEXITCODE -ne 0) {
				throw "$tool failed for $($case.Selector) with exit code $LASTEXITCODE"
			}
			if (-not ($output | Where-Object { $_ -is [string] -and $_.Contains($case.Pass) })) {
				throw "$tool did not report a passing $($case.Selector) test"
			}
			$summary = if ($tool -eq 'racecheck') {
				'RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'
			} else {
				'ERROR SUMMARY: 0 errors'
			}
			if (-not ($output | Where-Object { $_ -is [string] -and $_.Contains($summary) })) {
				throw "$tool did not report a clean sanitizer summary for $($case.Selector)"
			}
		}
	}
}
finally {
	$env:GOCUDA_REQUIRE_NATIVE_TEST = $originalRequireNative
	foreach ($file in @($simple, $scan)) {
		if (Test-Path -LiteralPath $file) { Remove-Item -LiteralPath $file }
	}
	Remove-Item -LiteralPath $directory
}
