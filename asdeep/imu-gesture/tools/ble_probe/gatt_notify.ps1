param(
    [string]$Address = "DD:D0:2D:67:CD:14",
    [int]$Seconds = 4
)

# Subscribe to the WT901BLE67 notify characteristic and dump raw bytes.
# Service 0000ffe5-0000-1000-8000-00805f9a34fb, notify char 0000ffe4-...-00805f9a34fb.

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($op, [Type]$resultType) {
    $m = $asTaskGeneric.MakeGenericMethod($resultType)
    $t = $m.Invoke($null, @($op))
    $t.Wait(-1) | Out-Null
    $t.Result
}

[Windows.Devices.Bluetooth.BluetoothLEDevice, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceService, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristic, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceServicesResult, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattCommunicationStatus, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattClientCharacteristicConfigurationDescriptorValue, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null

$SVC = [Guid]"0000ffe5-0000-1000-8000-00805f9a34fb"
$CHR = [Guid]"0000ffe4-0000-1000-8000-00805f9a34fb"

$hex = ($Address -replace ':', '')
$dev = Await ([Windows.Devices.Bluetooth.BluetoothLEDevice]::FromBluetoothAddressAsync([Convert]::ToUInt64($hex, 16))) ([Windows.Devices.Bluetooth.BluetoothLEDevice])
Write-Output ("NAME {0} STATUS {1}" -f $dev.Name, $dev.ConnectionStatus)

$services = Await ($dev.GetGattServicesAsync()) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceServicesResult])
$svc = $services.Services | Where-Object { $_.Uuid -eq $SVC } | Select-Object -First 1
if (-not $svc) { Write-Output "NO_SERVICE"; exit 1 }

$chars = Await ($svc.GetCharacteristicsAsync()) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult])
Write-Output ("CHARS {0}" -f $chars.Characteristics.Count)
foreach ($c in $chars.Characteristics) {
    Write-Output ("   {0}  {1}" -f $c.Uuid, $c.CharacteristicProperties)
}

$chr = $chars.Characteristics | Where-Object { $_.Uuid -eq $CHR } | Select-Object -First 1
if (-not $chr) { Write-Output "NO_NOTIFY_CHAR"; exit 1 }

$script:chunks = New-Object System.Collections.ArrayList
$script:total = 0

$handler = {
    param($sender, $e)
    $reader = [Windows.Storage.Streams.DataReader]::FromBuffer($e.CharacteristicValue)
    $len = [int]$reader.UnconsumedBufferLength
    $bytes = New-Object byte[] $len
    $reader.ReadBytes($bytes)
    $script:chunks.Add($bytes) | Out-Null
    $script:total += $len
}

$token = $chr.add_ValueChanged($handler)

$cfg = [Windows.Devices.Bluetooth.GenericAttributeProfile.GattClientCharacteristicConfigurationDescriptorValue]::Notify
$r = Await ($chr.WriteClientCharacteristicConfigurationDescriptorAsync($cfg)) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCommunicationStatus])
Write-Output ("CCCD {0}" -f $r)

Start-Sleep -Seconds $Seconds

$chr.remove_ValueChanged($token)
$null = Await ($chr.WriteClientCharacteristicConfigurationDescriptorAsync([Windows.Devices.Bluetooth.GenericAttributeProfile.GattClientCharacteristicConfigurationDescriptorValue]::None)) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCommunicationStatus])

Write-Output ("TOTAL {0} bytes in {1} chunks" -f $script:total, $script:chunks.Count)
$all = New-Object System.Collections.Generic.List[byte]
foreach ($c in $script:chunks) { $all.AddRange($c) }
$arr = $all.ToArray()
$head = ($arr | Select-Object -First 48 | ForEach-Object { $_.ToString("x2") }) -join " "
Write-Output ("HEAD {0}" -f $head)
$zeros = 0; $frames = 0
for ($i = 0; $i -lt $arr.Length; $i++) { if ($arr[$i] -eq 0x55) { $frames++ } }
Write-Output ("0x55 count {0}" -f $frames)
