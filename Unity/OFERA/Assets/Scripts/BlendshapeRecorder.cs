using System.Collections.Generic;
using System.IO;
using UnityEngine;
using System;

public class BlendshapeRecorder : MonoBehaviour
{
    public SkinnedMeshRenderer faceMeshRenderer;
    private StreamWriter writer;
    private List<string> blendshapeNames = new();
    private bool isRecording = false;

    public string BlendshapeSavePath = "RecordedBlendshapes";
    private string saveFilePath;

    public bool recordingStart = false;
    public bool recordingStop = false;

    void Start()
    {
        string timestamp = DateTime.Now.ToString("yyyy-MM-dd_HH-mm-ss");
        string saveFileName = $"BlendshapeData_{timestamp}.csv";

        string directoryPath = Path.Combine(Application.dataPath, BlendshapeSavePath);
        saveFilePath = Path.Combine(directoryPath, saveFileName);

        if (!Directory.Exists(directoryPath))
        {
            Directory.CreateDirectory(directoryPath);
        }

        int blendshapeCount = faceMeshRenderer.sharedMesh.blendShapeCount;

        for (int i = 0; i < blendshapeCount; i++)
        {
            blendshapeNames.Add(faceMeshRenderer.sharedMesh.GetBlendShapeName(i));
        }

        writer = new StreamWriter(saveFilePath);
        writer.WriteLine("Frame," + string.Join(",", blendshapeNames));
    }

    void FixedUpdate()
    {
        if (recordingStart)
        {
            StartRecording();
        }

        if (recordingStop)
        {
            recordingStart = false;
            StopRecording();
        }


        if (isRecording)
        {
            List<string> blendshapeValues = new List<string> { Time.frameCount.ToString() };
            for (int i = 0; i < blendshapeNames.Count; i++)
            {
                blendshapeValues.Add(faceMeshRenderer.GetBlendShapeWeight(i).ToString("F2"));
            }
            writer.WriteLine(string.Join(",", blendshapeValues));
        }
    }

    public void StartRecording()
    {
        isRecording = true;
    }

    public void StopRecording()
    {
        isRecording = false;
        if (writer != null)
        {
            writer.Close();
            writer = null;
            Debug.Log($"Blendshape data saved to: {saveFilePath}");
        }
    }

    void OnDestroy()
    {
        if (writer != null)
        {
            StopRecording();
        }
    }
}
