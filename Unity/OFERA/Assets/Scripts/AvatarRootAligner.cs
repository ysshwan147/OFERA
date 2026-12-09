using System.Collections;
using UnityEngine;

#if UNITY_EDITOR
using UnityEditor;
#endif

[DisallowMultipleComponent]
public class AvatarRootAligner : MonoBehaviour
{
    [Header("References")]
    [Tooltip("Center-eye or main camera. Uses Camera.main if omitted.")]
    public Transform cameraTransform;

    [Header("Placement")]
    [Tooltip("Placement distance in front of the camera, in meters.")]
    public float forwardDistance = 1.5f;
    [Tooltip("Additional placement height in meters.")]
    public float heightOffset = 0.0f;
    [Tooltip("Align horizontal rotation only.")]
    public bool alignYawOnly = true;
    [Tooltip("Snap to the floor using a raycast.")]
    public bool snapToFloor = false;
    [Tooltip("Layers included in floor raycasts.")]
    public LayerMask floorMask = ~0;

    [ContextMenu("Align Now")]
    public void AlignNow()
    {
        if (cameraTransform == null)
        {
            var cam = Camera.main;
            if (cam != null) cameraTransform = cam.transform;
        }

        if (cameraTransform == null)
        {
            Debug.LogWarning("[AvatarRootAligner] No camera found. Placement was skipped.");
            return;
        }

        Vector3 fwd = cameraTransform.forward;
        fwd.y = 0f;
        if (fwd.sqrMagnitude < 1e-6f) fwd = Vector3.forward;
        fwd.Normalize();

        Vector3 targetPos = cameraTransform.position + fwd * forwardDistance;
        targetPos.y += heightOffset;

        if (snapToFloor)
        {
            Ray ray = new Ray(targetPos + Vector3.up * 2f, Vector3.down);
            if (Physics.Raycast(ray, out RaycastHit hit, 10f, floorMask, QueryTriggerInteraction.Ignore))
            {
                targetPos = hit.point;
            }
        }

        Quaternion targetRot;
        if (alignYawOnly)
        {
            Vector3 camFwd = cameraTransform.forward;
            camFwd.y = 0f;
            if (camFwd.sqrMagnitude < 1e-6f) camFwd = Vector3.forward;
            camFwd = -camFwd;
            targetRot = Quaternion.LookRotation(camFwd, Vector3.up);
        }
        else
        {
            targetRot = cameraTransform.rotation * Quaternion.Euler(0, 180f, 0);
        }

        transform.SetPositionAndRotation(targetPos, targetRot);
    }
}

#if UNITY_EDITOR
[CustomEditor(typeof(AvatarRootAligner))]
public class AvatarRootAlignerEditor : Editor
{
    public override void OnInspectorGUI()
    {
        DrawDefaultInspector();

        var aligner = (AvatarRootAligner)target;

        EditorGUILayout.Space();
        if (GUILayout.Button("Align Now"))
        {
            Undo.RecordObject(aligner.transform, "Align Avatar Root");
            aligner.AlignNow();
            EditorUtility.SetDirty(aligner.transform);
        }
    }
}
#endif
