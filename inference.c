#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <stdint.h>
#include <time.h>
#include "mtnn_api.h"

// 错误处理宏
#define ONERROR(status, msg) \
do { \
    if ((status) != MTNN_SUCC) { \
        printf("Error: %s (code: %d)\n", msg, status); \
        goto error_exit; \
    } \
} while(0)

// 模拟数据生成
static void fill_dummy_data(const mtnn_tensor_mem* mem, const mtnn_tensor_attr* attr) {
    // 根据编译器建议，使用 qnt_type
    printf("  Filling input: qnt_type=%d, size=%u bytes\n", attr->qnt_type, mem->size);
    
    // 通常 qnt_type 为 0 或 1 代表 Float，其他代表量化类型
    // 这里假设 1 是 Float，你可以根据运行输出的 qnt_type 值来调整判断逻辑
    if (attr->qnt_type == 1) { 
        float* ptr = (float*)mem->logical_addr;
        size_t count = mem->size / sizeof(float);
        for (size_t i = 0; i < count; i++) ptr[i] = 0.5f; 
    } else { 
        int8_t* ptr = (int8_t*)mem->logical_addr;
        for (size_t i = 0; i < mem->size; i++) ptr[i] = 1; 
    }
}

// 加载模型到内存
static unsigned char* load_model(const char* filename, size_t* model_size) {
    FILE* fp = fopen(filename, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    *model_size = ftell(fp);
    rewind(fp);
    unsigned char* data = (unsigned char*)malloc(*model_size);
    if (!data) { fclose(fp); return NULL; }
    if (fread(data, 1, *model_size, fp) != *model_size) {
        free(data);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    return data;
}

int main() {
    const char* model_path = "/home/dev/demo1/output/result/onnx/cnn_model_int8/cnn_model.mtnn";
    
    unsigned char* model_data = NULL;
    size_t model_size = 0;
    mtnn_mgr network_mgr = 0; 
    mtnn_input_output_num io_num = {0};
    mtnn_tensor_mem *inputs_mem = NULL, *outputs_mem = NULL;
    int status = MTNN_ERR_FAIL;

    printf("=== MTNN Automated Inference (Fixed Version) ===\n");

    // 1. 加载模型
    model_data = load_model(model_path, &model_size);
    if (!model_data) {
        printf("Failed to load model at %s\n", model_path);
        return -1;
    }

    // 2. 初始化 NPU 环境
    mtnn_work_mode_t work_mode = {0};
    work_mode.init_flag = MTNN_FLAG_COLLECT_PERF_MASK; 
    work_mode.e_npu_mode = NPU_MODE_SEPARATE;
    work_mode.n_npu_device = 0;

    status = mtnn_init(&network_mgr, (void*)model_data, model_size, &work_mode);
    ONERROR(status, "mtnn_init");

    // 3. 获取 IO 数量
    status = mtnn_get(network_mgr, MTNN_GET_IN_OUT_NUM, &io_num, sizeof(io_num));
    ONERROR(status, "mtnn_get io_num");

    inputs_mem = (mtnn_tensor_mem*)calloc(io_num.n_input, sizeof(mtnn_tensor_mem));
    outputs_mem = (mtnn_tensor_mem*)calloc(io_num.n_output, sizeof(mtnn_tensor_mem));

    // 4. 填充输入
    status = mtnn_inputs_get(network_mgr, io_num.n_input, inputs_mem);
    ONERROR(status, "mtnn_inputs_get");

    for (int i = 0; i < io_num.n_input; i++) {
        mtnn_tensor_attr attr = {0};
        // 使用编译器建议的 MTNN_GET_INPUT_ATTR
        mtnn_get(network_mgr, MTNN_GET_INPUT_ATTR, &attr, i);
        fill_dummy_data(&inputs_mem[i], &attr);
    }

    // 5. 执行推理
    status = mtnn_inputs_set(network_mgr, io_num.n_input, NULL);
    ONERROR(status, "mtnn_inputs_set");

    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);

    status = mtnn_inference(network_mgr, NULL);
    ONERROR(status, "mtnn_inference");

    clock_gettime(CLOCK_MONOTONIC, &end);
    printf("Inference done. Time: %.4f s\n", (end.tv_sec - start.tv_sec) + (end.tv_nsec - start.tv_nsec) / 1e9);

    // 6. 获取并解析输出
    status = mtnn_outputs_get(network_mgr, io_num.n_output, outputs_mem);
    ONERROR(status, "mtnn_outputs_get");

    for (int i = 0; i < io_num.n_output; i++) {
        mtnn_tensor_attr attr = {0};
        // 使用编译器建议的 MTNN_GET_OUTPUT_ATTR
        mtnn_get(network_mgr, MTNN_GET_OUTPUT_ATTR, &attr, i);
        
        printf("Output %d (qnt_type=%d, size=%u):\n", i, attr.qnt_type, outputs_mem[i].size);
        
        if (attr.qnt_type == 1) { 
            float* out = (float*)outputs_mem[i].logical_addr;
            printf("  Float Result: %.4f, %.4f...\n", out[0], out[1]);
        } else { 
            int8_t* out = (int8_t*)outputs_mem[i].logical_addr;
            printf("  Int8 Result: %d, %d...\n", (int)out[0], (int)out[1]);
        }
    }

    status = MTNN_SUCC;

error_exit:
    if (inputs_mem) free(inputs_mem);
    if (outputs_mem) free(outputs_mem);
    if (network_mgr) mtnn_destroy(network_mgr);
    if (model_data) free(model_data);
    return (status == MTNN_SUCC) ? 0 : -1;
}