param(
    [string]$Address = "DD:D0:2D:67:CD:14",
    [int]$Seconds = 4
)

# C# based notify collector (PowerShell script-block handlers do not fire on WinRT threads).

$ErrorActionPreference = "Stop"

$src = @'
using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Windows.Devices.Bluetooth;
using Windows.Devices.Bluetooth.GenericAttributeProfile;
using Windows.Storage.Streams;

public static class BleNotify
{
    public static List<byte> Data = new List<byte>();
    public static int Chunks;
    public static string Log = "";

    public static async Task<string> RunAsync(ulong addr, int seconds)
    {
        var dev = await BluetoothLEDevice.FromBluetoothAddressAsync(addr);
        if (dev == null) return "device null";
        Log += "status=" + dev.ConnectionStatus + ";";
        var svcRes = await dev.GetGattServicesForUuidAsync(new Guid("0000ffe5-0000-1000-8000-00805f9a34fb"));
        if (svcRes.Status != GattCommunicationStatus.Success || svcRes.Services.Count == 0)
            return Log + "svc=" + svcRes.Status;
        var svc = svcRes.Services[0];
        var chrRes = await svc.GetCharacteristicsForUuidAsync(new Guid("0000ffe4-0000-1000-8000-00805f9a34fb"));
        if (chrRes.Status != GattCommunicationStatus.Success || chrRes.Characteristics.Count == 0)
            return Log + "chr=" + chrRes.Status;
        var chr = chrRes.Characteristics[0];
        chr.ValueChanged += (s, e) =>
        {
            var r = DataReader.FromBuffer(e.CharacteristicValue);
            var b = new byte[r.UnconsumedBufferLength];
            r.ReadBytes(b);
            lock (Data) { Data.AddRange(b); Chunks++; }
        };
        var st = await chr.WriteClientCharacteristicConfigurationDescriptorAsync(GattClientCharacteristicConfigurationDescriptorValue.Notify);
        Log += "cccd=" + st + ";";
        await Task.Delay(seconds * 1000);
        await chr.WriteClientCharacteristicConfigurationDescriptorAsync(GattClientCharacteristicConfigurationDescriptorValue.None);
        return Log + "total=" + Data.Count + " chunks=" + Chunks;
    }
}
'@

Add-Type -TypeDefinition $src -Language CSharp -ReferencedAssemblies "C:\Windows\System32\WinMetadata\Windows.winmd"

$hex = ($Address -replace ':', '')
$addr = [Convert]::ToUInt64($hex, 16)
$t = [BleNotify]::RunAsync($addr, $Seconds)
$t.GetAwaiter().GetResult()

if ([BleNotify]::Data.Count -gt 0) {
    $arr = [BleNotify]::Data.ToArray()
    Write-Output ("HEAD {0}" -f (($arr | Select-Object -First 48 | ForEach-Object { $_.ToString("x2") }) -join " "))
    $frames = 0
    for ($i = 0; $i -lt $arr.Length; $i++) { if ($arr[$i] -eq 0x55) { $frames++ } }
    Write-Output ("0x55 count {0}" -f $frames)
}
