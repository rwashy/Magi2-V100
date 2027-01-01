"""One MAGI-2 generator. Text, numeric controls, and save are native ComfyUI nodes."""
import sys
from pathlib import Path
from ._runtime.node import bridge
from ._runtime.node.contract import Request,QUALITY,COMPONENTS,DEFAULT_SEED,MAX_SEED,resolve_weights,require

MODES={"双卡":"dual","单卡":"single"}
LABELS={"model":"INT4 主模型","text_encoder":"文本编码器","lora":"六步 LoRA",
        "video_vae":"视频 VAE","audio_vae":"音频 VAE"}

def choices():
    # Component IDs identify a supported format even before it is installed.
    # File discovery runs at validation, so missing files cannot erase other fields.
    return {key:[value] for key,value in COMPONENTS.items()}

def video_result(path,info):
    from comfy_api.latest import InputImpl
    video=InputImpl.VideoFromFile(str(path))
    require(tuple(video.get_dimensions())==tuple(info["shape"][:2]) and video.get_frame_count()==info["frames"],
            "Decoded geometry does not match the receipt")
    require(abs(float(video.get_frame_rate())-info["shape"][3])<1e-6,"Unexpected frame rate")
    return video

class Sampler:
    CATEGORY="MAGI-2/V100"
    FUNCTION="sample"
    RETURN_TYPES=("VIDEO",)
    RETURN_NAMES=("video",)
    DESCRIPTION=("每次生成一条带声音的视频。INT4、v3 六步。前三档按视频注意力精算目标分配预算，"
                 "同时使用 H 专家筛选。关闭稀疏后使用完整注意力和原生 Top-8。设备数量独立选择。")

    @classmethod
    def INPUT_TYPES(cls):
        def pin(kind,tip):
            return (kind,{"forceInput":True,"tooltip":tip})
        fields=dict(prompt=pin("STRING","连接多行文本。"),width=pin("INT","像素宽度，16 的倍数。"),
                    height=pin("INT","像素高度，16 的倍数。"),seconds=pin("FLOAT","时长，秒数乘帧率应为整数。"),
                    fps=pin("FLOAT","帧率支持 25 或 12.5。"),
                    mode=(list(MODES),{"default":"双卡","tooltip":"运行模式，双卡需要两张空闲 V100。"}),
                    quality=(list(QUALITY),{"default":"均衡 · 30%","tooltip":"关闭稀疏时同时关闭专家筛选。"}))
        for key,options in choices().items():
            fields[key]=(options,{"tooltip":LABELS[key],"advanced":key!="model"})
        # Append the native seed control after legacy widgets to preserve their saved order.
        seed=("INT",{"default":DEFAULT_SEED,"min":0,"max":MAX_SEED,"step":1,
                     "control_after_generate":True,"tooltip":"固定种子可重复使用同一组初始噪声。选 randomize 可在每次生成后更换种子。"})
        return {"required":fields,"optional":{"seed":seed}}

    @classmethod
    def VALIDATE_INPUTS(cls,model):
        if model != COMPONENTS["model"]:
            return "请使用 MAGI-2 INT4 ConvRot 主模型。"
        try:
            resolve_weights()
        except ValueError as exc:
            return str(exc)
        return True

    @staticmethod
    def request(prompt,width,height,seconds,fps,mode,quality,seed=DEFAULT_SEED,**parts):
        require(type(mode) is str and type(quality) is str and mode in MODES and quality in QUALITY,"请选择运行模式与质量档位")
        require(set(parts)==set(COMPONENTS),"缺少模型组件")
        return Request(prompt,width,height,seconds,fps,QUALITY[quality],mode=MODES[mode],seed=seed,**parts)

    @classmethod
    def IS_CHANGED(cls,**kwargs):
        return float("nan")

    def sample(self,**kwargs):
        req=self.request(**kwargs)
        from comfy.model_management import throw_exception_if_processing_interrupted as check
        from comfy.utils import ProgressBar
        progress=ProgressBar(242)
        path,info=bridge.call(req,progress.update_absolute,check)
        result=video_result(path,info)
        progress.update_absolute(242)
        return (result,)

NODE_CLASS_MAPPINGS={"MAGI2V100GenerateAV":Sampler}
NODE_DISPLAY_NAME_MAPPINGS={"MAGI2V100GenerateAV":"Magi2 V100"}
