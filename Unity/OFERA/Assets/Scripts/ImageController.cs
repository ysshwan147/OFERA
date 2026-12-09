using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using TMPro;


[DisallowMultipleComponent]
public class ImageController : MonoBehaviour
{
    [Header("Targets")]
    [Tooltip("RawImage that displays the current image.")]
    public RawImage targetImage;

    [Header("UI")]
    [Tooltip("Optional caption. Uses the fallback Text component when available.")]
    public TextMeshProUGUI captionTMP;
    [Tooltip("Optional text that shows the remaining time.")]
    public TextMeshProUGUI timeTMP;

    [Header("Playback Flags (Inspector controllable)")]
    [Tooltip("Play all images in sequence.")]
    public bool continuousPlay = true;
    [Tooltip("Repeat the current image when continuous playback is disabled.")]
    public bool loop = false;
    [Tooltip("Request a move to the next image on the next update.")]
    public bool nextClip = false;
    [Tooltip("Advance automatically after each image duration.")]
    public bool timeLimitClip = false;

    [Header("List of Images")]
    public List<ImageItem> items = new List<ImageItem>();

    [Header("State")]
    public int currentIndex = 0;
    [Tooltip("Start playback automatically.")]
    public bool playOnStart = true;

    float _timer = 0f;
    bool _isPlaying = false;

    [Serializable]
    public struct ImageItem
    {
        [Tooltip("Texture to display.")]
        public Texture2D texture;
        [Tooltip("Caption. Uses the texture name if blank.")]
        public string text;
        [Tooltip("Display time in seconds when timed playback is enabled.")]
        public float duration;

        public ImageItem(Texture2D tex, string t = "", float d = 3f)
        {
            texture = tex;
            text = t;
            duration = Mathf.Max(0f, d);
        }
    }

    void Awake()
    {
        if (targetImage == null)
        {
            targetImage = GetComponentInChildren<RawImage>();
        }

        if (captionTMP == null) captionTMP = GetComponentInChildren<TextMeshProUGUI>();
    }

    void Start()
    {
        if (items.Count == 0)
        {
            Debug.LogWarning("[ImageController] No images are configured.");
            return;
        }

        currentIndex = Mathf.Clamp(currentIndex, 0, items.Count - 1);
        ApplyItem(currentIndex);

        _isPlaying = playOnStart;
        _timer = 0f;
    }

    void Update()
    {
        if (items.Count == 0 || targetImage == null) { UpdateTimeUI(0f, 0f, false); return; }

        // Keyboard controls: N advances, L toggles looping, C toggles sequence playback.
        if (Input.GetKeyDown(KeyCode.N)) nextClip = true;
        if (Input.GetKeyDown(KeyCode.L)) loop = !loop;
        if (Input.GetKeyDown(KeyCode.C)) continuousPlay = !continuousPlay;

        if (!_isPlaying)
        {
            UpdateTimeUI(0f, 0f, false);
            return;
        }

        var item = items[currentIndex];

        if (timeLimitClip)
        {
            _timer += Time.deltaTime;
            float dur = Mathf.Max(0.01f, item.duration <= 0f ? 3f : item.duration);

            UpdateTimeUI(_timer, dur, true);

            if (_timer >= dur)
            {
                _timer = 0f;
                GoNext_Auto();
            }
            nextClip = false;
        }
        else
        {
            UpdateTimeUI(0f, 0f, false);

            if (nextClip)
            {
                nextClip = false;
                GoNext_Manual();
            }
        }
    }

    // ====== Public Controls ======

    public void Play()
    {
        _isPlaying = true;
        _timer = 0f;
        targetImage.gameObject.SetActive(true);
        captionTMP.gameObject.SetActive(true);
        timeTMP.gameObject.SetActive(true);
    }

    public void Pause()
    {
        _isPlaying = false;
    }

    public void Stop()
    {
        _isPlaying = false;
        _timer = 0f;
        // currentIndex = 0;
        ApplyItem(currentIndex);
        targetImage.gameObject.SetActive(false);
        captionTMP.gameObject.SetActive(false);
        timeTMP.gameObject.SetActive(false);
    }

    public void SetIndex(int idx)
    {
        if (items.Count == 0) return;
        currentIndex = Mathf.Clamp(idx, 0, items.Count - 1);
        _timer = 0f;
        ApplyItem(currentIndex);
    }

    public void SetImageList(List<ImageItem> newItems, bool autoPlay = true, int startIndex = 0)
    {
        items = newItems ?? new List<ImageItem>();
        if (items.Count == 0) return;

        currentIndex = Mathf.Clamp(startIndex, 0, items.Count - 1);
        ApplyItem(currentIndex);
        _timer = 0f;
        _isPlaying = autoPlay;
    }

    // ====== Internal Transitions ======

    void GoNext_Auto()
    {
        if (continuousPlay)
        {
            int next = currentIndex + 1;
            if (next >= items.Count)
            {
                _isPlaying = false;
                return;
            }
            currentIndex = next;
            ApplyItem(currentIndex);
        }
        else
        {
            if (loop)
            {
                _timer = 0f;
                ApplyItem(currentIndex);
            }
            else
            {
                _isPlaying = false;
            }
        }
    }

    void GoNext_Manual()
    {
        if (continuousPlay)
        {
            int next = currentIndex + 1;
            if (next >= items.Count)
            {
                _isPlaying = false;
                return;
            }
            currentIndex = next;
            _timer = 0f;
            ApplyItem(currentIndex);
        }
        else
        {
            if (loop)
            {
                _timer = 0f;
                ApplyItem(currentIndex);
            }
            else
            {
                int next = currentIndex + 1;
                if (next >= items.Count)
                {
                    _isPlaying = false;
                    return;
                }
                currentIndex = next;
                _timer = 0f;
                ApplyItem(currentIndex);
            }
        }
    }

    // ====== Rendering ======

    void ApplyItem(int index)
    {
        if (items.Count == 0 || targetImage == null) return;

        index = Mathf.Clamp(index, 0, items.Count - 1);
        var item = items[index];

        if (item.texture != null)
        {
            targetImage.texture = item.texture;
            // targetImage.SetNativeSize();
        }
        else
        {
            targetImage.texture = null;
        }

        string label = !string.IsNullOrEmpty(item.text)
            ? item.text
            : (item.texture != null ? item.texture.name : string.Empty);


        if (captionTMP != null) captionTMP.text = label;

        _timer = 0f;
        if (timeLimitClip)
        {
            float dur = Mathf.Max(0.01f, items[index].duration <= 0f ? 3f : items[index].duration);
            UpdateTimeUI(0f, dur, true);
        }
        else
        {
            UpdateTimeUI(0f, 0f, false);
        }
    }

    void UpdateTimeUI(float elapsed, float duration, bool show)
    {
        if (timeTMP == null) return;

        if (!show || duration <= 0f)
        {
            timeTMP.text = "";
            return;
        }
        float remain = Mathf.Max(0f, duration - elapsed);
        timeTMP.text = remain.ToString("0.00");
    }
}
