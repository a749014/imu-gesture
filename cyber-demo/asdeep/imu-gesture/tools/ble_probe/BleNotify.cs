using System;
using System.Collections.Generic;
using System.Reflection;
using System.Threading;
using Windows.Devices.Bluetooth;
using Windows.Devices.Bluetooth.GenericAttributeProfile;
using Windows.Foundation;
using Windows.Storage.Streams;

public static class BleNotify
{
    public static List<byte> Data = new List<byte>();
    public static int Chunks;
    public static string Log = "";

    static T Wait<T>(IAsyncOperation<T> op)
    {
        while (op.Status == AsyncStatus.Started) Thread.Sleep(5);
        if (op.Status == AsyncStatus.Error) throw new Exception("async error " + op.ErrorCode.Message);
        return op.GetResults();
    }

    public static string Run(ulong addr, int seconds)
    {
        var dev = Wait(BluetoothLEDevice.FromBluetoothAddressAsync(addr));
        if (dev == null) return "device null";
        Log += "status=" + dev.ConnectionStatus + ";";
        var svcRes = Wait(dev.GetGattServicesForUuidAsync(new Guid("0000ffe5-0000-1000-8000-00805f9a34fb")));
        if (svcRes.Status != GattCommunicationStatus.Success || svcRes.Services.Count == 0)
            return Log + "svc=" + svcRes.Status;
        var svc = svcRes.Services[0];
        var chrRes = Wait(svc.GetCharacteristicsForUuidAsync(new Guid("0000ffe4-0000-1000-8000-00805f9a34fb")));
        if (chrRes.Status != GattCommunicationStatus.Success || chrRes.Characteristics.Count == 0)
            return Log + "chr=" + chrRes.Status;
        var chr = chrRes.Characteristics[0];

        var addM = typeof(GattCharacteristic).GetMethod("add_ValueChanged");
        var remM = typeof(GattCharacteristic).GetMethod("remove_ValueChanged");
        Log += "addM=" + (addM != null) + ";";
        TypedEventHandler<GattCharacteristic, GattValueChangedEventArgs> handler = OnChanged;
        var token = addM.Invoke(chr, new object[] { handler });

        var st = Wait(chr.WriteClientCharacteristicConfigurationDescriptorAsync(GattClientCharacteristicConfigurationDescriptorValue.Notify));
        Log += "cccd=" + st + ";";
        Thread.Sleep(seconds * 1000);
        Wait(chr.WriteClientCharacteristicConfigurationDescriptorAsync(GattClientCharacteristicConfigurationDescriptorValue.None));
        try { remM.Invoke(chr, new object[] { token }); } catch { }
        return Log + "total=" + Data.Count + " chunks=" + Chunks;
    }

    static void OnChanged(GattCharacteristic sender, GattValueChangedEventArgs e)
    {
        var r = DataReader.FromBuffer(e.CharacteristicValue);
        var b = new byte[r.UnconsumedBufferLength];
        r.ReadBytes(b);
        lock (Data) { Data.AddRange(b); Chunks++; }
    }
}
