#include "plugin.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace {

// Musical clock ratios for Sync mode (16 steps)
static constexpr int NUM_SYNC_RATIOS = 16;
static constexpr float SYNC_RATIOS[NUM_SYNC_RATIOS] = {
    1.0f / 8.0f,
    1.0f / 6.0f,
    1.0f / 5.0f,
    1.0f / 4.0f,
    1.0f / 3.0f,
    1.0f / 2.0f,
    2.0f / 3.0f,
    3.0f / 4.0f,
    1.0f,
    4.0f / 3.0f,
    3.0f / 2.0f,
    2.0f,
    3.0f,
    4.0f,
    6.0f,
    8.0f,
};

static const char* const SYNC_RATIO_LABELS[NUM_SYNC_RATIOS] = {
    "1/8", "1/6", "1/5", "1/4", "1/3", "1/2", "2/3", "3/4",
    "x1",  "4/3", "3/2", "x2",  "x3",  "x4",  "x6",  "x8",
};

static constexpr float MIN_DELAY_SEC = 0.001f;  // 1 ms
static constexpr float MAX_DELAY_SEC = 2.75f;   // 2.75 s (enough for long dub delays)
static constexpr float MAX_BUFFER_SEC = 4.0f;   // Headroom for slow clocks & sample rates

// Cubic Hermite (Catmull-Rom) interpolation for clean pitch-shifted delay taps
inline float hermiteInterp(float ym1, float y0, float y1, float y2, float t) {
    float c0 = y0;
    float c1 = 0.5f * (y1 - ym1);
    float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
    float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
    return ((c3 * t + c2) * t + c1) * t + c0;
}

// Soft saturator in the feedback path so >100% feedback self-oscillates musically
inline float softClip(float x) {
    // Keep normal Eurorack (+/- 5V) clean, gently saturate above ~8V
    constexpr float drive = 1.0f / 9.0f;
    return 9.0f * std::tanh(x * drive);
}

struct DelayLine {
    std::vector<float> buf;
    size_t writeIdx = 0;

    // Tape (slewed) read position
    float currentDelaySamples = 4800.0f;

    // Crossfade (dual-tap) state
    float tapADelay = 4800.0f;
    float tapBDelay = 4800.0f;
    float xfadePos = 0.0f;  // 0 = tapA active, 1 = tapB active
    bool xfadeActive = false;
    bool xfadeTargetB = true;

    void resize(size_t samples) {
        if (buf.size() != samples) {
            buf.assign(samples, 0.0f);
            writeIdx = 0;
        }
    }

    void clear() {
        std::fill(buf.begin(), buf.end(), 0.0f);
        writeIdx = 0;
    }

    inline float readCubic(float delaySamples) const {
        const size_t n = buf.size();
        if (n < 4) return 0.0f;
        delaySamples = clamp(delaySamples, 1.0f, static_cast<float>(n - 3));
        float readPos = static_cast<float>(writeIdx) - delaySamples;
        while (readPos < 0.0f) readPos += static_cast<float>(n);
        size_t i0 = static_cast<size_t>(readPos) % n;
        float frac = readPos - std::floor(readPos);

        size_t im1 = (i0 + n - 1) % n;
        size_t i1 = (i0 + 1) % n;
        size_t i2 = (i0 + 2) % n;
        return hermiteInterp(buf[im1], buf[i0], buf[i1], buf[i2], frac);
    }

    float read(float targetDelaySamples, bool fadeMode, float sampleRate) {
        if (!fadeMode) {
            // Tape / pitch-shift mode: smooth exponential slew
            float slewCoeff = 1.0f - std::exp(-1.0f / (0.045f * sampleRate));
            currentDelaySamples += (targetDelaySamples - currentDelaySamples) * slewCoeff;
            tapADelay = currentDelaySamples;
            tapBDelay = currentDelaySamples;
            xfadeActive = false;
            return readCubic(currentDelaySamples);
        } else {
            // Crossfade mode: glitch-free, pitch-free jumps
            float activeDelay = xfadeTargetB ? tapBDelay : tapADelay;
            if (!xfadeActive && std::abs(targetDelaySamples - activeDelay) > 8.0f) {
                if (xfadeTargetB) {
                    tapADelay = targetDelaySamples;
                    xfadeTargetB = false;
                } else {
                    tapBDelay = targetDelaySamples;
                    xfadeTargetB = true;
                }
                xfadeActive = true;
            }

            if (xfadeActive) {
                float step = 1.0f / std::max(1.0f, 0.025f * sampleRate);  // 25 ms crossfade
                if (xfadeTargetB) {
                    xfadePos += step;
                    if (xfadePos >= 1.0f) {
                        xfadePos = 1.0f;
                        xfadeActive = false;
                        currentDelaySamples = tapBDelay;
                    }
                } else {
                    xfadePos -= step;
                    if (xfadePos <= 0.0f) {
                        xfadePos = 0.0f;
                        xfadeActive = false;
                        currentDelaySamples = tapADelay;
                    }
                }
            } else {
                currentDelaySamples = xfadeTargetB ? tapBDelay : tapADelay;
            }

            float a = readCubic(tapADelay);
            float b = readCubic(tapBDelay);
            // Equal-power-ish cosine crossfade
            float gB = 0.5f - 0.5f * std::cos(xfadePos * static_cast<float>(M_PI));
            return a * (1.0f - gB) + b * gB;
        }
    }

    inline void write(float sample) {
        if (buf.empty()) return;
        buf[writeIdx] = sample;
        writeIdx = (writeIdx + 1) % buf.size();
    }
};

struct TimeParamQuantity : ParamQuantity {
    std::string getDisplayValueString() override;
};

}  // namespace

struct ChronoDelay : Module {
    enum ParamId {
        TIME_PARAM,
        TIME_CV_ATTEN_PARAM,
        FEEDBACK_PARAM,
        FEEDBACK_CV_ATTEN_PARAM,
        MIX_PARAM,
        ROUTING_MODE_PARAM,  // 0 = Single, 1 = Dual, 2 = Ping-Pong
        SYNC_BUTTON_PARAM,
        HOLD_BUTTON_PARAM,
        FADE_BUTTON_PARAM,   // 0 = Tape (pitch shift), 1 = Fade (crossfade)
        PARAMS_LEN
    };
    enum InputId {
        IN_L_INPUT,
        IN_R_INPUT,
        TIME_CV_INPUT,
        FEEDBACK_CV_INPUT,
        MIX_CV_INPUT,
        CLOCK_INPUT,
        HOLD_GATE_INPUT,
        RETURN_INPUT,
        INPUTS_LEN
    };
    enum OutputId {
        OUT_L_OUTPUT,
        OUT_R_OUTPUT,
        SEND_OUTPUT,
        OUTPUTS_LEN
    };
    enum LightId {
        SYNC_LIGHT,
        HOLD_LIGHT,
        FADE_LIGHT,
        CLOCK_LIGHT,
        LIGHTS_LEN
    };

    DelayLine delayL;
    DelayLine delayR;

    // Toggle states
    bool syncEnabled = false;
    bool holdLatched = false;
    bool fadeMode = false;
    bool holdOverdub = false;  // Context menu: false = Loop, true = Overdub

    dsp::SchmittTrigger syncBtnTrig;
    dsp::SchmittTrigger holdBtnTrig;
    dsp::SchmittTrigger fadeBtnTrig;
    dsp::SchmittTrigger clockTrig;
    dsp::SchmittTrigger holdGateTrig;
    dsp::PulseGenerator clockLedPulse;

    // Clock tracking
    float timeSinceClock = 0.0f;
    float measuredClockPeriod = 0.5f;  // Default 120 BPM (0.5 s)
    bool clockActive = false;

    // Simple 1-pole DC blocker for feedback path
    float dcStateL = 0.0f;
    float dcStateR = 0.0f;

    ChronoDelay() {
        config(PARAMS_LEN, INPUTS_LEN, OUTPUTS_LEN, LIGHTS_LEN);

        configParam<TimeParamQuantity>(TIME_PARAM, 0.0f, 1.0f, 0.35f, "Delay Time");
        configParam(TIME_CV_ATTEN_PARAM, -1.0f, 1.0f, 0.0f, "Time CV Attenuverter", "%", 0.0f, 100.0f);
        configParam(FEEDBACK_PARAM, 0.0f, 1.1f, 0.4f, "Feedback", "%", 0.0f, 100.0f);
        configParam(FEEDBACK_CV_ATTEN_PARAM, -1.0f, 1.0f, 0.0f, "Feedback CV Attenuverter", "%", 0.0f, 100.0f);
        configParam(MIX_PARAM, 0.0f, 1.0f, 0.5f, "Dry / Wet Mix", "%", 0.0f, 100.0f);
        configSwitch(ROUTING_MODE_PARAM, 0.0f, 2.0f, 2.0f, "Routing Mode", {"Single", "Dual", "Ping-Pong"});
        configButton(SYNC_BUTTON_PARAM, "Clock Sync");
        configButton(HOLD_BUTTON_PARAM, "Hold / Freeze");
        configButton(FADE_BUTTON_PARAM, "Time Smoothing (Tape / Fade)");

        configInput(IN_L_INPUT, "Left Audio (mono normalled)");
        configInput(IN_R_INPUT, "Right Audio");
        configInput(TIME_CV_INPUT, "Delay Time CV");
        configInput(FEEDBACK_CV_INPUT, "Feedback CV");
        configInput(MIX_CV_INPUT, "Dry / Wet Mix CV");
        configInput(CLOCK_INPUT, "Clock Sync");
        configInput(HOLD_GATE_INPUT, "Hold / Freeze Gate");
        configInput(RETURN_INPUT, "Feedback Loop Return");

        configOutput(OUT_L_OUTPUT, "Left Audio");
        configOutput(OUT_R_OUTPUT, "Right Audio");
        configOutput(SEND_OUTPUT, "Feedback Loop Send");

        configBypass(IN_L_INPUT, OUT_L_OUTPUT);
        configBypass(IN_R_INPUT, OUT_R_OUTPUT);

        updateBufferSizes(48000.0f);
    }

    void updateBufferSizes(float sampleRate) {
        size_t maxSamples = static_cast<size_t>(std::ceil(MAX_BUFFER_SEC * sampleRate)) + 16;
        delayL.resize(maxSamples);
        delayR.resize(maxSamples);
    }

    void onSampleRateChange(const SampleRateChangeEvent& e) override {
        updateBufferSizes(e.sampleRate);
    }

    void onReset(const ResetEvent& e) override {
        Module::onReset(e);
        syncEnabled = false;
        holdLatched = false;
        fadeMode = false;
        holdOverdub = false;
        delayL.clear();
        delayR.clear();
        dcStateL = 0.0f;
        dcStateR = 0.0f;
    }

    float computeDelaySeconds(float normTime) const {
        normTime = clamp(normTime, 0.0f, 1.0f);
        if (syncEnabled && clockActive) {
            int idx = clamp(static_cast<int>(std::round(normTime * (NUM_SYNC_RATIOS - 1))), 0, NUM_SYNC_RATIOS - 1);
            return clamp(measuredClockPeriod * SYNC_RATIOS[idx], MIN_DELAY_SEC, MAX_BUFFER_SEC - 0.05f);
        }
        // Exponential sweep from MIN_DELAY_SEC to MAX_DELAY_SEC
        float ratio = MAX_DELAY_SEC / MIN_DELAY_SEC;
        return MIN_DELAY_SEC * std::pow(ratio, normTime);
    }

    void process(const ProcessArgs& args) override {
        const float sr = args.sampleRate;
        const float dt = args.sampleTime;

        // Toggle buttons
        if (syncBtnTrig.process(params[SYNC_BUTTON_PARAM].getValue())) {
            syncEnabled = !syncEnabled;
        }
        if (holdBtnTrig.process(params[HOLD_BUTTON_PARAM].getValue())) {
            holdLatched = !holdLatched;
        }
        if (fadeBtnTrig.process(params[FADE_BUTTON_PARAM].getValue())) {
            fadeMode = !fadeMode;
        }

        // Clock detection
        if (inputs[CLOCK_INPUT].isConnected()) {
            timeSinceClock += dt;
            if (clockTrig.process(inputs[CLOCK_INPUT].getVoltage(), 0.1f, 1.0f)) {
                if (timeSinceClock > 0.01f && timeSinceClock < 4.0f) {
                    if (!clockActive) {
                        measuredClockPeriod = timeSinceClock;
                    } else {
                        // Gentle smoothing to avoid jitter while tracking tempo changes
                        measuredClockPeriod += (timeSinceClock - measuredClockPeriod) * 0.25f;
                    }
                    clockActive = true;
                }
                timeSinceClock = 0.0f;
                clockLedPulse.trigger(0.05f);
            }
            if (timeSinceClock > 4.0f) {
                clockActive = false;
            }
        } else {
            clockActive = false;
            timeSinceClock = 0.0f;
        }

        // Hold state: latched button XOR/OR gate input
        bool holdGate = inputs[HOLD_GATE_INPUT].isConnected() && inputs[HOLD_GATE_INPUT].getVoltage() >= 1.0f;
        bool holdActive = holdLatched || holdGate;

        // Delay time calculation
        float timeNorm = params[TIME_PARAM].getValue();
        if (inputs[TIME_CV_INPUT].isConnected()) {
            timeNorm += (inputs[TIME_CV_INPUT].getVoltage() / 5.0f) * params[TIME_CV_ATTEN_PARAM].getValue();
        }
        float delaySec = computeDelaySeconds(timeNorm);
        float delaySamples = delaySec * sr;

        // Feedback calculation
        float feedback = params[FEEDBACK_PARAM].getValue();
        if (inputs[FEEDBACK_CV_INPUT].isConnected()) {
            feedback += (inputs[FEEDBACK_CV_INPUT].getVoltage() / 5.0f) * params[FEEDBACK_CV_ATTEN_PARAM].getValue();
        }
        feedback = clamp(feedback, 0.0f, 1.15f);

        // Dry / Wet mix
        float mix = params[MIX_PARAM].getValue();
        if (inputs[MIX_CV_INPUT].isConnected()) {
            mix += inputs[MIX_CV_INPUT].getVoltage() / 10.0f;
        }
        mix = clamp(mix, 0.0f, 1.0f);

        // Audio inputs (L normalled to R)
        float inL = inputs[IN_L_INPUT].getVoltage();
        float inR = inputs[IN_R_INPUT].isConnected() ? inputs[IN_R_INPUT].getVoltage() : inL;

        // Read delayed taps
        int routingMode = static_cast<int>(std::round(params[ROUTING_MODE_PARAM].getValue()));
        float wetL = delayL.read(delaySamples, fadeMode, sr);
        float wetR = (routingMode == 0) ? wetL : delayR.read(delaySamples, fadeMode, sr);

        // Send output (mono sum in dual/ping-pong, wetL in single)
        float sendSignal = (routingMode == 0) ? wetL : 0.5f * (wetL + wetR);
        outputs[SEND_OUTPUT].setVoltage(sendSignal);

        // Return input (replaces feedback source when patched)
        bool hasReturn = inputs[RETURN_INPUT].isConnected();
        float retSignal = hasReturn ? inputs[RETURN_INPUT].getVoltage() : 0.0f;

        // DC blocker coefficient (~5 Hz)
        float dcAlpha = 1.0f - std::exp(-2.0f * static_cast<float>(M_PI) * 5.0f * dt);

        auto dcBlock = [dcAlpha](float x, float& state) {
            state += dcAlpha * (x - state);
            return x - state;
        };

        // Write next samples into delay buffers
        if (holdActive) {
            // Freeze buffer: recycle at unity gain (optionally overdub new input)
            float addL = holdOverdub ? inL : 0.0f;
            float addR = holdOverdub ? inR : 0.0f;
            if (routingMode == 0) {
                delayL.write(softClip(wetL + addL));
                delayR.write(0.0f);
            } else if (routingMode == 1) {
                delayL.write(softClip(wetL + addL));
                delayR.write(softClip(wetR + addR));
            } else {
                // Ping-pong freeze: keep bouncing L <-> R
                delayL.write(softClip(wetR + addL));
                delayR.write(softClip(wetL));
            }
        } else {
            if (routingMode == 0) {
                // Single delay line
                float fbSource = hasReturn ? retSignal : wetL;
                float writeVal = softClip(dcBlock(inL + fbSource * feedback, dcStateL));
                delayL.write(writeVal);
                delayR.write(0.0f);
            } else if (routingMode == 1) {
                // Dual stereo delay
                float fbL = hasReturn ? retSignal : wetL;
                float fbR = hasReturn ? retSignal : wetR;
                delayL.write(softClip(dcBlock(inL + fbL * feedback, dcStateL)));
                delayR.write(softClip(dcBlock(inR + fbR * feedback, dcStateR)));
            } else {
                // Ping-Pong: mono/stereo input into L -> R -> L
                float monoIn = inputs[IN_R_INPUT].isConnected() ? 0.5f * (inL + inR) : inL;
                float fbToL = hasReturn ? retSignal : wetR;
                delayL.write(softClip(dcBlock(monoIn + fbToL * feedback, dcStateL)));
                delayR.write(softClip(dcBlock(wetL, dcStateR)));
            }
        }

        // Output mix
        float outL = inL * (1.0f - mix) + wetL * mix;
        float outR = inR * (1.0f - mix) + wetR * mix;
        outputs[OUT_L_OUTPUT].setVoltage(outL);
        outputs[OUT_R_OUTPUT].setVoltage(outR);

        // Update lights
        lights[SYNC_LIGHT].setBrightness(syncEnabled ? 1.0f : 0.0f);
        lights[HOLD_LIGHT].setBrightness(holdActive ? 1.0f : 0.0f);
        lights[FADE_LIGHT].setBrightness(fadeMode ? 1.0f : 0.0f);
        lights[CLOCK_LIGHT].setBrightness(clockLedPulse.process(dt) ? 1.0f : 0.0f);
    }

    json_t* dataToJson() override {
        json_t* rootJ = json_object();
        json_object_set_new(rootJ, "syncEnabled", json_boolean(syncEnabled));
        json_object_set_new(rootJ, "holdLatched", json_boolean(holdLatched));
        json_object_set_new(rootJ, "fadeMode", json_boolean(fadeMode));
        json_object_set_new(rootJ, "holdOverdub", json_boolean(holdOverdub));
        return rootJ;
    }

    void dataFromJson(json_t* rootJ) override {
        if (json_t* j = json_object_get(rootJ, "syncEnabled")) syncEnabled = json_boolean_value(j);
        if (json_t* j = json_object_get(rootJ, "holdLatched")) holdLatched = json_boolean_value(j);
        if (json_t* j = json_object_get(rootJ, "fadeMode")) fadeMode = json_boolean_value(j);
        if (json_t* j = json_object_get(rootJ, "holdOverdub")) holdOverdub = json_boolean_value(j);
    }
};

namespace {
std::string TimeParamQuantity::getDisplayValueString() {
    auto* m = dynamic_cast<ChronoDelay*>(module);
    float v = getValue();
    if (m && m->syncEnabled) {
        int idx = clamp(static_cast<int>(std::round(v * (NUM_SYNC_RATIOS - 1))), 0, NUM_SYNC_RATIOS - 1);
        return std::string(SYNC_RATIO_LABELS[idx]);
    }
    float ratio = MAX_DELAY_SEC / MIN_DELAY_SEC;
    float sec = MIN_DELAY_SEC * std::pow(ratio, clamp(v, 0.0f, 1.0f));
    if (sec < 1.0f) {
        return string::f("%.1f ms", sec * 1000.0f);
    }
    return string::f("%.2f s", sec);
}
}  // namespace

struct ChronoDelayWidget : ModuleWidget {
    ChronoDelayWidget(ChronoDelay* module) {
        setModule(module);
        setPanel(createPanel(asset::plugin(pluginInstance, "res/ChronoDelay.svg")));

        // Corner screws
        addChild(createWidget<ScrewSilver>(Vec(RACK_GRID_WIDTH, 0)));
        addChild(createWidget<ScrewSilver>(Vec(box.size.x - 2 * RACK_GRID_WIDTH, 0)));
        addChild(createWidget<ScrewSilver>(Vec(RACK_GRID_WIDTH, RACK_GRID_HEIGHT - RACK_GRID_WIDTH)));
        addChild(createWidget<ScrewSilver>(Vec(box.size.x - 2 * RACK_GRID_WIDTH, RACK_GRID_HEIGHT - RACK_GRID_WIDTH)));

        // Panel is 12HP = 60.96 mm x 128.5 mm
        // Top section: Large TIME knob + FEEDBACK knob
        addParam(createParamCentered<RoundBigBlackKnob>(mm2px(Vec(20.0f, 27.0f)), module, ChronoDelay::TIME_PARAM));
        addParam(createParamCentered<RoundBlackKnob>(mm2px(Vec(46.0f, 27.0f)), module, ChronoDelay::FEEDBACK_PARAM));

        // Attenuverters + Mix
        addParam(createParamCentered<Trimpot>(mm2px(Vec(13.0f, 47.0f)), module, ChronoDelay::TIME_CV_ATTEN_PARAM));
        addParam(createParamCentered<Trimpot>(mm2px(Vec(30.5f, 47.0f)), module, ChronoDelay::FEEDBACK_CV_ATTEN_PARAM));
        addParam(createParamCentered<RoundSmallBlackKnob>(mm2px(Vec(48.0f, 47.0f)), module, ChronoDelay::MIX_PARAM));

        // Mode controls row: SYNC button, HOLD button, FADE button, ROUTING 3-way switch
        addParam(createParamCentered<VCVButton>(mm2px(Vec(12.0f, 65.0f)), module, ChronoDelay::SYNC_BUTTON_PARAM));
        addChild(createLightCentered<SmallLight<GreenLight>>(mm2px(Vec(12.0f, 59.0f)), module, ChronoDelay::SYNC_LIGHT));

        addParam(createParamCentered<VCVButton>(mm2px(Vec(25.0f, 65.0f)), module, ChronoDelay::HOLD_BUTTON_PARAM));
        addChild(createLightCentered<SmallLight<RedLight>>(mm2px(Vec(25.0f, 59.0f)), module, ChronoDelay::HOLD_LIGHT));

        addParam(createParamCentered<VCVButton>(mm2px(Vec(38.0f, 65.0f)), module, ChronoDelay::FADE_BUTTON_PARAM));
        addChild(createLightCentered<SmallLight<BlueLight>>(mm2px(Vec(38.0f, 59.0f)), module, ChronoDelay::FADE_LIGHT));

        addParam(createParamCentered<CKSSThree>(mm2px(Vec(51.5f, 65.0f)), module, ChronoDelay::ROUTING_MODE_PARAM));

        // CV & Control Jacks (Row 1: y = 84mm)
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(11.0f, 84.0f)), module, ChronoDelay::TIME_CV_INPUT));
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(24.0f, 84.0f)), module, ChronoDelay::FEEDBACK_CV_INPUT));
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(37.0f, 84.0f)), module, ChronoDelay::MIX_CV_INPUT));
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(50.0f, 84.0f)), module, ChronoDelay::CLOCK_INPUT));
        addChild(createLightCentered<TinyLight<YellowLight>>(mm2px(Vec(55.5f, 79.0f)), module, ChronoDelay::CLOCK_LIGHT));

        // Loop & Hold Gate Jacks (Row 2: y = 99mm)
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(11.0f, 99.0f)), module, ChronoDelay::HOLD_GATE_INPUT));
        addOutput(createOutputCentered<PJ301MPort>(mm2px(Vec(30.5f, 99.0f)), module, ChronoDelay::SEND_OUTPUT));
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(50.0f, 99.0f)), module, ChronoDelay::RETURN_INPUT));

        // Audio I/O Jacks (Row 3: y = 114mm)
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(11.0f, 114.0f)), module, ChronoDelay::IN_L_INPUT));
        addInput(createInputCentered<PJ301MPort>(mm2px(Vec(24.0f, 114.0f)), module, ChronoDelay::IN_R_INPUT));
        addOutput(createOutputCentered<PJ301MPort>(mm2px(Vec(37.0f, 114.0f)), module, ChronoDelay::OUT_L_OUTPUT));
        addOutput(createOutputCentered<PJ301MPort>(mm2px(Vec(50.0f, 114.0f)), module, ChronoDelay::OUT_R_OUTPUT));
    }

    void draw(const DrawArgs& args) override {
        ModuleWidget::draw(args);

        NVGcontext* vg = args.vg;
        nvgFontFaceId(vg, APP->window->uiFont->handle);
        nvgTextAlign(vg, NVG_ALIGN_CENTER | NVG_ALIGN_MIDDLE);

        auto drawLabel = [vg](float xMm, float yMm, float size, NVGcolor col, const char* txt) {
            Vec p = mm2px(Vec(xMm, yMm));
            nvgFontSize(vg, size);
            nvgFillColor(vg, col);
            nvgText(vg, p.x, p.y, txt, nullptr);
        };

        const NVGcolor cTitle  = nvgRGB(0xe2, 0xe8, 0xf0);
        const NVGcolor cLabel  = nvgRGB(0x94, 0xa3, 0xb8);
        const NVGcolor cBright = nvgRGB(0xcb, 0xd5, 0xe1);
        const NVGcolor cOut    = nvgRGB(0x93, 0xc5, 0xfd);
        const NVGcolor cClk    = nvgRGB(0xfa, 0xcc, 0x15);
        const NVGcolor cHold   = nvgRGB(0xf8, 0x71, 0x71);

        drawLabel(30.48f, 6.5f, 12.5f, cTitle, "CHRONODELAY");

        drawLabel(20.0f, 16.0f, 8.5f, cLabel, "TIME");
        drawLabel(46.0f, 16.0f, 8.5f, cLabel, "FEEDBACK");

        // Live readout under TIME knob
        std::string readout = "FREE";
        if (auto* m = dynamic_cast<ChronoDelay*>(module)) {
            float v = m->params[ChronoDelay::TIME_PARAM].getValue();
            if (m->syncEnabled) {
                int idx = clamp(static_cast<int>(std::round(v * (NUM_SYNC_RATIOS - 1))), 0, NUM_SYNC_RATIOS - 1);
                readout = std::string("SYNC ") + SYNC_RATIO_LABELS[idx];
            } else {
                float sec = m->computeDelaySeconds(v);
                readout = (sec < 1.0f) ? string::f("%.0fms", sec * 1000.0f) : string::f("%.2fs", sec);
            }
        }
        drawLabel(20.0f, 36.2f, 7.5f, cOut, readout.c_str());

        drawLabel(13.0f, 40.2f, 7.0f, cLabel, "TIME CV");
        drawLabel(30.5f, 40.2f, 7.0f, cLabel, "FB CV");
        drawLabel(48.0f, 40.2f, 7.5f, cLabel, "MIX");

        drawLabel(12.0f, 72.2f, 7.0f, cBright, "SYNC");
        drawLabel(25.0f, 72.2f, 7.0f, cBright, "HOLD");
        drawLabel(38.0f, 72.2f, 7.0f, cBright, "FADE");
        drawLabel(51.5f, 57.5f, 6.5f, cLabel, "PP");
        drawLabel(51.5f, 72.8f, 6.5f, cLabel, "1/2/PP");

        drawLabel(11.0f, 90.8f, 6.5f, cLabel, "TIME");
        drawLabel(24.0f, 90.8f, 6.5f, cLabel, "FB");
        drawLabel(37.0f, 90.8f, 6.5f, cLabel, "MIX");
        drawLabel(50.0f, 90.8f, 6.5f, cClk,   "CLK");

        drawLabel(11.0f, 105.8f, 6.5f, cHold,  "HOLD");
        drawLabel(30.5f, 105.8f, 6.5f, cOut,   "SEND");
        drawLabel(50.0f, 105.8f, 6.5f, cLabel, "RET");

        drawLabel(11.0f, 120.5f, 7.0f, cTitle, "IN L");
        drawLabel(24.0f, 120.5f, 7.0f, cTitle, "IN R");
        drawLabel(37.0f, 120.5f, 7.0f, cOut,   "OUT L");
        drawLabel(50.0f, 120.5f, 7.0f, cOut,   "OUT R");

        drawLabel(30.48f, 125.6f, 6.2f, cLabel, "GREAT LIGHT HARVEST");
    }

    void appendContextMenu(Menu* menu) override {
        auto* m = dynamic_cast<ChronoDelay*>(module);
        if (!m) return;
        menu->addChild(new MenuSeparator);
        menu->addChild(createBoolPtrMenuItem("Hold Overdub (instead of pure Loop)", "", &m->holdOverdub));
        menu->addChild(createMenuItem("Clear Delay Buffers", "", [m]() {
            m->delayL.clear();
            m->delayR.clear();
        }));
    }
};

Model* modelChronoDelay = createModel<ChronoDelay, ChronoDelayWidget>("ChronoDelay");
