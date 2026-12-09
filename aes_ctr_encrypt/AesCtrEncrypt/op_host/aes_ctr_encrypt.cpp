
#include "aes_ctr_encrypt_tiling.h"
#include "register/op_def_registry.h"
#include "platform/platform_ascendc.h"


namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{

  AesCtrEncryptTilingData tiling;
//   uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    uint64_t totalLength = static_cast<uint64_t>(context->GetInputTensor(0)->GetShapeSize());

    // 按平台 AIV 核数并行；以 32 字节为单位自适应 blockDim
    const uint32_t kDataUnitBytes = 32;
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum == 0) {
        aivNum = 8;
    }
    uint64_t totalUnits = (totalLength + kDataUnitBytes - 1) / kDataUnitBytes;
    uint32_t blockDim = totalUnits < static_cast<uint64_t>(aivNum) ?
        static_cast<uint32_t>(totalUnits) : aivNum;
    if (blockDim == 0) {
        blockDim = 1;
    }
    context->SetBlockDim(blockDim);
    tiling.set_totalLength(totalLength);
    tiling.set_tileNum(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x1_shape;
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
const auto inputDataType = context->GetInputDataType(0);
context->SetOutputDataType(0, inputDataType);
return ge::GRAPH_SUCCESS;
}
}


namespace ops {
class AesCtrEncrypt : public OpDef {
public:
    explicit AesCtrEncrypt(const char* name) : OpDef(name)
    {
        this->Input("plaintext")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("cyphertext")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b")
                      .AddConfig("ascend910")
                      .AddConfig("ascend310p");
    }
};

OP_ADD(AesCtrEncrypt);
}
