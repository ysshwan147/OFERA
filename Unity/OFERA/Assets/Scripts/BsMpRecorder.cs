using System;
using System.Collections.Generic;
using UnityEngine;
using System.Net.Sockets;

public class BsMpRecorder : MonoBehaviour
{
    public string serverIP = "127.0.0.1";
    public int serverPort = 50051;

    private TcpClient client;
    private NetworkStream stream;

    public bool start_send = false;

    public Camera cam;

    public SkinnedMeshRenderer faceMeshRenderer;
    // Legacy mesh index order used by the recording scene.
    private readonly List<string> unityBlendshapeOrder = new List<string> {
    "eyeWideLeft", "eyeWideRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "cheekSquintLeft", "cheekSquintRight",
    "mouthRollUpper", "eyeBlinkLeft", "eyeBlinkRight", "mouthClose", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthPressLeft", "mouthPressRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthDimpleLeft", "mouthDimpleRight", "jawLeft", "jawRight", "eyeSquintLeft", "eyeSquintRight",
    "mouthLowerDownLeft", "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "mouthSmileLeft", "mouthSmileRight", "mouthLeft", "mouthRight", "mouthPucker", "jawForward", "jawOpen",
    "mouthRollLower", "cheekPuff", "noseSneerRight", "noseSneerLeft", "mouthShrugLower", "mouthShrugUpper",
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight"
};

    // The recording scene renders a mirrored head. Preserve the paired capture order.
    private readonly List<string> mirroredCaptureOrder = new List<string> {
    "browDownRight", "browDownLeft", "browInnerUp", "browOuterUpRight", "browOuterUpLeft", "cheekPuff",
    "cheekSquintRight", "cheekSquintLeft", "eyeBlinkRight", "eyeBlinkLeft", "eyeLookDownRight", "eyeLookDownLeft",
    "eyeLookInRight", "eyeLookInLeft", "eyeLookOutRight", "eyeLookOutLeft", "eyeLookUpRight", "eyeLookUpLeft",
    "eyeSquintRight", "eyeSquintLeft", "eyeWideRight", "eyeWideLeft", "jawForward", "jawRight", "jawOpen", "jawLeft",
    "mouthClose", "mouthDimpleRight", "mouthDimpleLeft", "mouthFrownRight", "mouthFrownLeft", "mouthFunnel",
    "mouthRight", "mouthLowerDownRight", "mouthLowerDownLeft", "mouthPressRight", "mouthPressLeft",
    "mouthPucker", "mouthLeft", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileRight", "mouthSmileLeft", "mouthStretchRight", "mouthStretchLeft", "mouthUpperUpRight",
    "mouthUpperUpLeft", "noseSneerRight", "noseSneerLeft"
};


    private Dictionary<string, int> blendshapeNameToIndex;
    private int[] serverOrderedIndices;

    private void InitializeBlendshapeIndexMap()
    {
        blendshapeNameToIndex = new Dictionary<string, int>();
        for (int i = 0; i < unityBlendshapeOrder.Count; i++)
        {
            blendshapeNameToIndex[unityBlendshapeOrder[i]] = i;
        }

        serverOrderedIndices = new int[mirroredCaptureOrder.Count];
        for (int i = 0; i < mirroredCaptureOrder.Count; i++)
        {
            string name = mirroredCaptureOrder[i];
            if (blendshapeNameToIndex.TryGetValue(name, out int index))
            {
                serverOrderedIndices[i] = index;
            }
            else
            {
                serverOrderedIndices[i] = -1;
            }
        }
    }

    void Start()
    {
        InitializeBlendshapeIndexMap();

        try
        {
            client = new TcpClient(serverIP, serverPort);
            stream = client.GetStream();
            UnityEngine.Debug.Log("Connected to Python server");
        }
        catch (Exception e)
        {
            UnityEngine.Debug.LogError("Connection failed: " + e.Message);
        }

        
    }

    void Update()
    {
        if (start_send)
        {
            SendFrameData();
        }

    }

    void OnApplicationQuit()
    {
        stream?.Close();
        client?.Close();
    }

    private void SendFrameData()
    {
        try
        {
            RenderTexture rt = new RenderTexture(512, 512, 24);
            cam.targetTexture = rt;
            Texture2D tex = new Texture2D(512, 512, TextureFormat.RGB24, false);
            cam.Render();
            RenderTexture.active = rt;
            tex.ReadPixels(new Rect(0, 0, 512, 512), 0, 0);
            tex.Apply();
            cam.targetTexture = null;
            RenderTexture.active = null;
            UnityEngine.Object.Destroy(rt);
            byte[] pngBytes = tex.EncodeToPNG();
            UnityEngine.Object.Destroy(tex);

            List<float> blendshapeList = new List<float>();
            foreach (int index in serverOrderedIndices)
            {
                blendshapeList.Add(index >= 0 ? faceMeshRenderer.GetBlendShapeWeight(index) : 0f);
            }
            byte[] blendshapeBytes = new byte[blendshapeList.Count * 4];
            Buffer.BlockCopy(blendshapeList.ToArray(), 0, blendshapeBytes, 0, blendshapeBytes.Length);

            // Packet: two big-endian lengths, then float32 scores and PNG bytes.
            byte[] blendshapeLen = BitConverter.GetBytes(System.Net.IPAddress.HostToNetworkOrder(blendshapeBytes.Length));
            byte[] imageLen = BitConverter.GetBytes(System.Net.IPAddress.HostToNetworkOrder(pngBytes.Length));

            stream.Write(blendshapeLen, 0, 4);
            stream.Write(imageLen, 0, 4);
            stream.Write(blendshapeBytes, 0, blendshapeBytes.Length);
            stream.Write(pngBytes, 0, pngBytes.Length);
        }
        catch (Exception e)
        {
            UnityEngine.Debug.LogError("Error sending frame data: " + e.Message);
        }
    }

}
