param(
    [string]$Address = "DD:D0:2D:67:CD:14",
    [int]$Seconds = 5
)

# Collect notify bytes via Register-ObjectEvent (script-block handlers do not run on WinRT threads).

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

$svcRes = Await ($dev.GetGattServicesForUuidAsync($SVC)) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceServicesResult])
$svc = $svcRes.Services[0]
$chrRes = Await ($svc.GetCharacteristicsForUuidAsync($CHR)) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult])
$chr = $chrRes.Characteristics[0]

$id = "wt" + (Get-Random)
$sub = Register-ObjectEvent -InputObject $chr -EventName "ValueChanged" -SourceIdentifier $id
Write-Output ("SUBSCRIBED {0}" -f ($null -ne $sub))

$cfg = [Windows.Devices.Bluetooth.GenericAttributeProfile.GattClientCharacteristicConfigurationDescriptorValue]::Notify
$r = Await ($chr.WriteClientCharacteristicConfigurationDescriptorAsync($cfg)) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCommunicationStatus])
Write-Output ("CCCD {0}" -f $r)

Start-Sleep -Seconds $Seconds

$events = @(Get-Event -SourceIdentifier $id -ErrorAction SilentlyContinue)
Write-Output ("EVENTS {0}" -f $events.Count)

$all = New-Object System.Collections.Generic.List[byte]
foreach ($e in $events) {
    try {
        $buf = $e.SourceEventArgs.CharacteristicValue
        $reader = [Windows.Storage.Streams.DataReader]::FromBuffer($buf)
        $len = [int]$reader.UnconsumedBufferLength
        $bytes = New-Object byte[] $len
        $reader.ReadBytes($bytes)
        $all.AddRange($bytes)
    } catch { Write-Output ("ERR " + $_.Exception.Message) }
}
Remove-Event -SourceIdentifier $id -ErrorAction SilentlyContinue
Unregister-Event -SourceIdentifier $id -ErrorAction SilentlyContinue
$null = Await ($chr.WriteClientCharacteristicConfigurationDescriptorAsync([Windows.Devices.Bluetooth.GenericAttributeProfile.GattClientCharacteristicConfigurationDescriptorValue]::None)) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCommunicationStatus])

Write-Output ("TOTAL {0} bytes" -f $all.Count)
if ($all.Count -gt 0) {
    $arr = $all.ToArray()
    Write-Output ("HEAD {0}" -f (($arr | Select-Object -First 48 | ForEach-Object { $_.ToString("x2") }) -join " "))
    $frames = 0
    for ($i = 0; $i -lt $arr.Length; $i++) { if ($arr[$i] -eq 0x55) { $frames++ } }
    Write-Output ("0x55 count {0}" -f $frames)
}
