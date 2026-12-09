using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using System.Net.Sockets;
using System.Text;
using Newtonsoft.Json;

public class ARKit2GaussianAvatars : MonoBehaviour
{
    public GaussianSplatting gaussianSplatting;

    public string serverIP = "127.0.0.1";
    public int serverPort = 50051;

    public GameObject headPly;
    public GameObject flameGeneric;
    public GameObject jawBone;
    public GameObject leftEye;
    public GameObject rightEye;

    private TcpClient client;
    private NetworkStream stream;
    private SkinnedMeshRenderer arkitRenderer;
    private SkinnedMeshRenderer flameRenderer;

    public bool start_send = false;

    [SerializeField] private bool mirrorExpressions;
    private Mesh blendshapeMesh;
    private string[] blendshapeNames;
    private string[] mirroredBlendshapeNames;

    private byte[] updateBytes;
    private float[] updateFloats;
    private StreamedData frameUpdate;

    public int flame_out_dim = 50;

    [SerializeField] private string currentModel = null;
    private string defaultModel;

    private Dictionary<string, StreamedData> initCache = new();
    private Dictionary<string, int> modelIds = new();

    [SerializeField] private GameObject characterAvatarHead;
    [SerializeField] private GameObject characterAvatarLeftEye;
    [SerializeField] private GameObject characterAvatarRightEye;
    [SerializeField] private GameObject characterAvatarMouth;

    [SerializeField]
    private bool hideCharacterAvatar = true;

    public struct StreamedData
    {
        public float[] expr, jawPose, eyesPose;
        public float[] pos, rot, scale, opacity, sh;
        public int count;
    }
    private class PendingInit
    {
        public string name;
        public StreamedData sd;
        public int count;
    }


    void Start()
    {
        if (headPly == null || gaussianSplatting == null || flame_out_dim != 50)
        {
            UnityEngine.Debug.LogError("Assign the headset mesh and Gaussian renderer; flame_out_dim must be 50.");
            enabled = false;
            return;
        }
        arkitRenderer = headPly.GetComponent<SkinnedMeshRenderer>();
        if (arkitRenderer == null || arkitRenderer.sharedMesh == null)
        {
            UnityEngine.Debug.LogError("The headset object requires a SkinnedMeshRenderer with a mesh.");
            enabled = false;
            return;
        }
        gaussianSplatting = gaussianSplatting.GetComponent<GaussianSplatting>();

        if (flameGeneric != null)
            flameRenderer = flameGeneric.GetComponent<SkinnedMeshRenderer>();

        if (hideCharacterAvatar)
            ActivateCharacterModel();

        try
        {
            client = new TcpClient(serverIP, serverPort);
            stream = client.GetStream();
            stream.ReadTimeout = 120000;
            stream.WriteTimeout = 120000;
            UnityEngine.Debug.Log("Connected to Python server");
        }
        catch (Exception e)
        {
            UnityEngine.Debug.LogError("Connection failed: " + e.Message);
            enabled = false;
            return;
        }


        try
        {
            byte[] request = Encoding.UTF8.GetBytes("{\"cmd\":\"list\"}");
            WriteMessage(request);
            var response = JsonConvert.DeserializeObject<Dictionary<string, string[]>>(Encoding.UTF8.GetString(ReadMessage()));
            if (response == null || !response.ContainsKey("models")) throw new InvalidOperationException("Missing model list");
            var modelNames = response["models"];
            if (modelNames == null || modelNames.Length == 0) throw new InvalidOperationException("No models advertised by the server");
            currentModel = null;
            PreloadModel(modelNames);
            defaultModel = modelNames[0];
            if (!modelIds.ContainsKey(defaultModel)) throw new InvalidOperationException($"Default model '{defaultModel}' was not loaded");
            // The experiment scene keeps the tracked ARKit avatar until a model is selected.
            if (!hideCharacterAvatar)
                ActivateModel(defaultModel);
        }
        catch (Exception error)
        {
            UnityEngine.Debug.LogError("Model initialization failed: " + error.Message);
            stream?.Close();
            client?.Close();
            enabled = false;
        }
    }

    void Update()
    {
        if (Input.GetKeyDown(KeyCode.M))
        {
            mirrorExpressions = !mirrorExpressions;
            Debug.Log($"Expression mirror {(mirrorExpressions ? "on" : "off")}");
        }

        if (!start_send)
        {
            if (NumberKeyPressed(KeyCode.Alpha1, KeyCode.Keypad1)) ActivateModel(defaultModel == "matrix" ? "matrix" : "mat");
            if (NumberKeyPressed(KeyCode.Alpha2, KeyCode.Keypad2)) ActivateModel(defaultModel == "linear" ? "linear" : "mp2flame");
            if (NumberKeyPressed(KeyCode.Alpha3, KeyCode.Keypad3)) ActivateModel("non_bda");
            if (NumberKeyPressed(KeyCode.Alpha4, KeyCode.Keypad4)) ActivateModel("non_mia");
            if (NumberKeyPressed(KeyCode.Alpha5, KeyCode.Keypad5)) ActivateModel(defaultModel);
            if (NumberKeyPressed(KeyCode.Alpha6, KeyCode.Keypad6)) ActivateModel("non_mia_non_bda");
            if (NumberKeyPressed(KeyCode.Alpha7, KeyCode.Keypad7)) DeActivateModels();
            if (NumberKeyPressed(KeyCode.Alpha8, KeyCode.Keypad8)) ActivateCharacterModel();
            if (currentModel != null && Input.GetKeyDown(KeyCode.T)) start_send = true;
        }
        if (start_send && Input.GetKeyDown(KeyCode.F)) { start_send = false; }

        if (start_send && currentModel != null && modelIds.ContainsKey(currentModel))
        {
            Mesh mesh = arkitRenderer.sharedMesh;
            if (mesh == null)
                return;
            if (mesh != blendshapeMesh)
                CacheBlendshapeNames(mesh);

            string[] names = mirrorExpressions ? mirroredBlendshapeNames : blendshapeNames;
            var blendshapes = new Dictionary<string, float>(names.Length);
            for (int i = 0; i < names.Length; i++)
                blendshapes[names[i]] = arkitRenderer.GetBlendShapeWeight(i);

            float[] gaussianBytes = SendBlendshapes(blendshapes);

            if (gaussianBytes == null) return;

            StreamedData streamedData = DataParsing(gaussianBytes);
            if (streamedData.count != initCache[currentModel].count)
            {
                UnityEngine.Debug.LogError("Gaussian count changed after initialization.");
                start_send = false;
                return;
            }

            int id = modelIds[currentModel];



            streamedData.opacity = initCache[currentModel].opacity;
            streamedData.sh = initCache[currentModel].sh;


            gaussianSplatting.UpdateStreamedModelDataById(id, streamedData.pos, streamedData.rot, streamedData.scale, streamedData.opacity, streamedData.sh, streamedData.count);

            if (flameRenderer != null)
            {
                for (int i = 0; i < Mathf.Min(flame_out_dim, flameRenderer.sharedMesh.blendShapeCount - 300); i++)
                {
                    flameRenderer.SetBlendShapeWeight(300 + i, streamedData.expr[i] * 100f);
                }

                // Apply jaw pose (Euler angles)
                if (jawBone != null) jawBone.transform.localRotation = Quaternion.Euler(
                    streamedData.jawPose[0],
                    -streamedData.jawPose[1],
                    -streamedData.jawPose[2]
                );

                // Apply eye poses
                if (leftEye != null) leftEye.transform.localRotation = Quaternion.Euler(
                    streamedData.eyesPose[0],
                    -streamedData.eyesPose[1],
                    -streamedData.eyesPose[2]
                );
                if (rightEye != null) rightEye.transform.localRotation = Quaternion.Euler(
                    streamedData.eyesPose[3],
                    -streamedData.eyesPose[4],
                    -streamedData.eyesPose[5]
                );
            }
        }
    }

    private void CacheBlendshapeNames(Mesh mesh)
    {
        blendshapeMesh = mesh;
        blendshapeNames = new string[mesh.blendShapeCount];
        mirroredBlendshapeNames = new string[mesh.blendShapeCount];
        for (int i = 0; i < blendshapeNames.Length; i++)
        {
            string name = mesh.GetBlendShapeName(i);
            blendshapeNames[i] = name;
            mirroredBlendshapeNames[i] = MirrorBlendshapeName(name);
        }
    }

    private static string MirrorBlendshapeName(string name)
    {
        if (!name.StartsWith("bls_head.", StringComparison.Ordinal))
            return name;
        if (name.EndsWith("Left", StringComparison.Ordinal))
            return name.Substring(0, name.Length - "Left".Length) + "Right";
        if (name.EndsWith("Right", StringComparison.Ordinal))
            return name.Substring(0, name.Length - "Right".Length) + "Left";
        return name;
    }

    private static bool NumberKeyPressed(KeyCode number, KeyCode keypad)
    {
        return Input.GetKeyDown(number) || Input.GetKeyDown(keypad);
    }

    void OnApplicationQuit()
    {
        stream?.Close();
        client?.Close();
    }

    void OnDestroy()
    {
        stream?.Dispose();
        client?.Dispose();
        modelIds.Clear();
        initCache.Clear();
        updateBytes = null;
        updateFloats = null;
        frameUpdate = default;
    }

    void PreloadModel(params string[] modelNames)
    {
        var pending = new List<PendingInit>();


        foreach (var name in modelNames)
        {
            try
            {

                SendCommandSelect(name, false);

                float[] init = InitReceiveResponse();
                if (init == null || init.Length == 0)
                {
                    Debug.LogError($"[{name}] No initialization data received.");
                    continue;
                }

                var sd = InitDataParsing(init);
                if (sd.count <= 0)
                {
                    Debug.LogError($"[{name}] Invalid Gaussian count.");
                    continue;
                }

                pending.Add(new PendingInit { name = name, sd = sd, count = sd.count });
            }
            catch (Exception e)
            {
                Debug.LogError($"[{name}] Preload failed: {e.Message}");
            }
        }

        if (pending.Count == 0)
        {
            Debug.LogWarning("No Gaussian models could be preloaded.");
            return;
        }


        pending.Sort((a, b) => a.count.CompareTo(b.count));


        foreach (var item in pending)
        {
            var sd = item.sd;
            int id = gaussianSplatting.AddStreamedModelData(sd.pos, sd.rot, sd.scale, sd.opacity, sd.sh, sd.count);
            if (id <= 0)
            {
                Debug.LogError($"[{item.name}] Failed to register the streamed model.");
                continue;
            }


            gaussianSplatting.SetStreamedModelActive(id, false);

            modelIds[item.name] = id;
            initCache[item.name] = new StreamedData { count = sd.count, opacity = sd.opacity, sh = sd.sh };
            Debug.Log($"[{item.name}] Preloaded {item.count} Gaussians (model {id}).");
        }
    }

    void ActivateModel(string name)
    {
        if (string.IsNullOrEmpty(name) || !modelIds.ContainsKey(name) || currentModel == name) return;

        SendCommandSelect(name, true);


        foreach (var kv in modelIds) gaussianSplatting.SetStreamedModelActive(kv.Value, false);
        gaussianSplatting.SetStreamedModelActive(modelIds[name], true);

        currentModel = name;

        if (hideCharacterAvatar)
        {
            if (characterAvatarHead != null) characterAvatarHead.SetActive(false);
            if (characterAvatarLeftEye != null) characterAvatarLeftEye.SetActive(false);
            if (characterAvatarRightEye != null) characterAvatarRightEye.SetActive(false);
            if (characterAvatarMouth != null) characterAvatarMouth.SetActive(false);
        }

        Debug.Log($"[{name}] Activated.");
    }

    void DeActivateModels()
    {
        string name = currentModel;


        foreach (var kv in modelIds) gaussianSplatting.SetStreamedModelActive(kv.Value, false);
        if (name != null && modelIds.ContainsKey(name)) gaussianSplatting.SetStreamedModelActive(modelIds[name], false);

        currentModel = null;
    }

    void ActivateCharacterModel()
    {
        string name = currentModel;


        foreach (var kv in modelIds) gaussianSplatting.SetStreamedModelActive(kv.Value, false);
        if (name != null && modelIds.ContainsKey(name)) gaussianSplatting.SetStreamedModelActive(modelIds[name], false);

        currentModel = null;

        if (characterAvatarHead != null) characterAvatarHead.SetActive(true);
        if (characterAvatarLeftEye != null) characterAvatarLeftEye.SetActive(true);
        if (characterAvatarRightEye != null) characterAvatarRightEye.SetActive(true);
        if (characterAvatarMouth != null) characterAvatarMouth.SetActive(true);
    }


    private void SendCommandSelect(string modelName, bool no_init)
    {
        var obj = new Dictionary<string, object> {
            {"cmd", "select"},
            {"model", modelName},
            {"no_init", no_init }
        };
        string json = JsonConvert.SerializeObject(obj);
        WriteMessage(Encoding.UTF8.GetBytes(json));
    }

    // Requests use big-endian byte lengths; Gaussian floats remain little-endian.
    private void WriteMessage(byte[] message)
    {
        byte[] prefix = BitConverter.GetBytes(System.Net.IPAddress.HostToNetworkOrder(message.Length));
        stream.Write(prefix, 0, prefix.Length);
        stream.Write(message, 0, message.Length);
    }

    private byte[] ReadExact(int count, byte[] reuse = null)
    {
        byte[] buffer = reuse != null && reuse.Length == count ? reuse : new byte[count];
        int offset = 0;
        while (offset < count)
        {
            int received = stream.Read(buffer, offset, count - offset);
            if (received == 0) throw new System.IO.EndOfStreamException("Python server disconnected");
            offset += received;
        }
        return buffer;
    }

    private byte[] ReadMessage(byte[] reuse = null)
    {
        int length = System.Net.IPAddress.NetworkToHostOrder(BitConverter.ToInt32(ReadExact(4), 0));
        if (length <= 0 || length > 256 * 1024 * 1024) throw new InvalidOperationException("Invalid packet length");
        return ReadExact(length, reuse);
    }

    private float[] ReadFloats()
    {
        byte[] message = ReadMessage();
        if (message.Length % sizeof(float) != 0) throw new InvalidOperationException("Invalid float packet");
        float[] result = new float[message.Length / sizeof(float)];
        Buffer.BlockCopy(message, 0, result, 0, message.Length);
        return result;
    }

    private float[] SendBlendshapes(Dictionary<string, float> blendshapes)
    {
        try
        {
            WriteMessage(Encoding.UTF8.GetBytes(JsonConvert.SerializeObject(blendshapes)));
            updateBytes = ReadMessage(updateBytes);
            if (updateBytes.Length % sizeof(float) != 0) throw new InvalidOperationException("Invalid float packet");
            int count = updateBytes.Length / sizeof(float);
            if (updateFloats == null || updateFloats.Length != count) updateFloats = new float[count];
            Buffer.BlockCopy(updateBytes, 0, updateFloats, 0, updateBytes.Length);
            return updateFloats;
        }
        catch (Exception error)
        {
            UnityEngine.Debug.LogError("Inference connection failed: " + error.Message);
            start_send = false;
            enabled = false;
            stream?.Close();
            client?.Close();
            return null;
        }
    }

    private float[] InitReceiveResponse() { return ReadFloats(); }

    private StreamedData InitDataParsing(float[] data)
    {
        float[] flameData = new float[109];
        if (data.Length < 109 || (data.Length - 109) % 59 != 0) throw new InvalidOperationException("Invalid initialization packet");
        float[] gaussianData = new float[data.Length - 109];

        Buffer.BlockCopy(data, 0, flameData, 0, flameData.Length * sizeof(float));
        Buffer.BlockCopy(data, flameData.Length * sizeof(float), gaussianData, 0, gaussianData.Length * sizeof(float));

        if (gaussianData.Length % 59 != 0)
        {
            UnityEngine.Debug.LogError("Gaussian data length is invalid!");
        }

        float[] expr = new float[100];
        float[] jawPose = new float[3];
        float[] eyesPose = new float[6];

        Buffer.BlockCopy(flameData, 0, expr, 0, 100 * sizeof(float));
        Buffer.BlockCopy(flameData, 100 * sizeof(float), jawPose, 0, 3 * sizeof(float));
        Buffer.BlockCopy(flameData, 103 * sizeof(float), eyesPose, 0, 6 * sizeof(float));

        int count = gaussianData.Length / 59;
        float[] pos = new float[count * 3];
        float[] rot = new float[count * 4];
        float[] scale = new float[count * 3];
        float[] opacity = new float[count];
        float[] sh = new float[count * 48];

        for (int i = 0; i < count; i++)
        {
            Array.Copy(gaussianData, i * 59 + 0, pos, i * 3, 3);
            Array.Copy(gaussianData, i * 59 + 3, rot, i * 4, 4);
            Array.Copy(gaussianData, i * 59 + 7, scale, i * 3, 3);
            opacity[i] = gaussianData[i * 59 + 10];
            Array.Copy(gaussianData, i * 59 + 11, sh, i * 48, 48);
        }

        return new StreamedData
        {
            expr = expr,
            jawPose = jawPose,
            eyesPose = eyesPose,
            pos = pos,
            rot = rot,
            scale = scale,
            opacity = opacity,
            sh = sh,
            count = count
        };

    }

    private StreamedData DataParsing(float[] data)
    {
        int prefix = flame_out_dim + 9;
        if (data.Length < prefix || (data.Length - prefix) % 10 != 0)
            throw new InvalidOperationException("Invalid update packet");

        int count = (data.Length - prefix) / 10;
        if (frameUpdate.pos == null || frameUpdate.count != count)
        {
            frameUpdate = new StreamedData
            {
                count = count,
                expr = new float[flame_out_dim],
                jawPose = new float[3],
                eyesPose = new float[6],
                pos = new float[count * 3],
                rot = new float[count * 4],
                scale = new float[count * 3],
            };
        }

        Array.Copy(data, 0, frameUpdate.expr, 0, flame_out_dim);
        Array.Copy(data, flame_out_dim, frameUpdate.jawPose, 0, 3);
        Array.Copy(data, flame_out_dim + 3, frameUpdate.eyesPose, 0, 6);
        for (int i = 0; i < count; i++)
        {
            int offset = prefix + i * 10;
            Array.Copy(data, offset, frameUpdate.pos, i * 3, 3);
            Array.Copy(data, offset + 3, frameUpdate.rot, i * 4, 4);
            Array.Copy(data, offset + 7, frameUpdate.scale, i * 3, 3);
        }
        return frameUpdate;
    }
}
