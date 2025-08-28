"""
FastAPI 应用主入口
"""
import asyncio
import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Depends, Header
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from fastapi.exceptions import RequestValidationError

from .config import settings, validate_config
from .models import SearchRequest, HealthResponse, MetricsResponse, ErrorResponse
from .services import sse_service, health_service, metrics_service
from .utils import (
    format_sse_event,
    log_request_info,
    sanitize_error_message,
    rate_limiter
)

# 配置日志
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(settings.log_file) if settings.log_file else logging.NullHandler()
    ]
)

logger = logging.getLogger(__name__)

# API Key 认证
api_key_header = APIKeyHeader(name="Authorization", auto_error=False)

async def get_api_key(authorization: str = Header(None)):
    """
    验证 API Key
    
    Args:
        authorization: Authorization header
        
    Returns:
        验证通过
        
    Raises:
        HTTPException: 验证失败
    """
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Missing Authorization header"
        )
    
    # 提取 Bearer token
    try:
        scheme, token = authorization.split()
        if scheme.lower() != 'bearer':
            raise HTTPException(
                status_code=401,
                detail="Invalid authentication scheme. Use 'Bearer <token>'"
            )
    except ValueError:
        raise HTTPException(
            status_code=401,
            detail="Invalid Authorization header format"
        )
    
    # 验证 token
    if token != settings.mcp_api_key:
        raise HTTPException(
            status_code=403,
            detail="Invalid API key"
        )
    
    return token

@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info(f"启动 {settings.app_name} v{settings.app_version}")
    
    # 验证配置
    try:
        validate_config()
        logger.info("配置验证通过")
    except ValueError as e:
        logger.error(f"配置验证失败: {e}")
        raise
    
    yield
    
    logger.info(f"关闭 {settings.app_name}")

# 创建 FastAPI 应用
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="MCP SSE Server for Tavily Search API",
    lifespan=lifespan
)

# 添加 CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应该限制具体的域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 请求日志中间件
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """记录请求日志"""
    start_time = time.time()
    client_ip = request.client.host
    
    # 增加活跃连接数
    metrics_service.increment_active_connections()
    
    try:
        response = await call_next(request)
        process_time = time.time() - start_time
        
        # 记录请求信息
        log_request_info(
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            response_time=process_time,
            client_ip=client_ip
        )
        
        # 记录指标
        success = 200 <= response.status_code < 400
        metrics_service.record_request(success, process_time)
        
        return response
        
    except Exception as e:
        process_time = time.time() - start_time
        logger.error(f"请求处理失败: {request.method} {request.url.path} - {sanitize_error_message(e)}")
        
        # 记录指标
        metrics_service.record_request(False, process_time)
        
        raise
    finally:
        # 减少活跃连接数
        metrics_service.decrement_active_connections()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    健康检查端点
    
    Returns:
        健康检查结果
    """
    try:
        health_data = await health_service.check_health()
        return HealthResponse(
            status=health_data["status"],
            version=settings.app_version,
            timestamp=str(time.time()),
            uptime=health_data["uptime"]
        )
    except Exception as e:
        logger.error(f"健康检查失败: {sanitize_error_message(e)}")
        raise HTTPException(status_code=500, detail="Health check failed")

@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics(api_key: str = Depends(get_api_key)):
    """
    获取服务指标
    
    Returns:
        服务指标数据
    """
    metrics_data = metrics_service.get_metrics()
    return MetricsResponse(
        total_requests=metrics_data["total_requests"],
        successful_requests=metrics_data["successful_requests"],
        failed_requests=metrics_data["failed_requests"],
        average_response_time=metrics_data["average_response_time"],
        active_connections=metrics_data["active_connections"],
        timestamp=str(time.time())
    )

@app.post("/search")
async def search(
    request: SearchRequest,
    api_key: str = Depends(get_api_key)
):
    """
    搜索端点 - SSE 流式响应
    
    Args:
        request: 搜索请求
        api_key: API key
        
    Returns:
        SSE 流式响应
    """
    # 检查速率限制
    client_ip = request.client.host if hasattr(request, 'client') else "unknown"
    if not rate_limiter.is_allowed(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later."
        )
    
    logger.info(f"收到搜索请求: {request.query} (max_results: {request.max_results})")
    
    try:
        # 创建 SSE 流
        stream_generator = sse_service.create_search_stream(request)
        
        return StreamingResponse(
            stream_generator,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "Access-Control-Allow-Origin": "*",
                "Access-Control-Allow-Headers": "*",
            }
        )
        
    except Exception as e:
        logger.error(f"搜索请求处理失败: {sanitize_error_message(e)}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )

@app.post("/search/json")
async def search_json(
    request: SearchRequest,
    api_key: str = Depends(get_api_key)
):
    """
    搜索端点 - JSON 响应（非流式）
    
    Args:
        request: 搜索请求
        api_key: API key
        
    Returns:
        JSON 响应
    """
    # 检查速率限制
    client_ip = request.client.host if hasattr(request, 'client') else "unknown"
    if not rate_limiter.is_allowed(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later."
        )
    
    logger.info(f"收到 JSON 搜索请求: {request.query}")
    
    try:
        # 执行搜索
        search_response = await sse_service.search_service.search(request)
        
        return search_response
        
    except Exception as e:
        logger.error(f"JSON 搜索请求处理失败: {sanitize_error_message(e)}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error"
        )

@app.get("/")
async def root():
    """
    根路径
    
    Returns:
        服务信息
    """
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "description": "MCP SSE Server for Tavily Search API",
        "endpoints": {
            "health": "/health",
            "metrics": "/metrics",
            "search": "/search (SSE)",
            "search_json": "/search/json"
        }
    }

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """
    HTTP 异常处理器
    
    Args:
        request: 请求对象
        exc: 异常对象
        
    Returns:
        错误响应
    """
    logger.warning(f"HTTP 异常: {exc.status_code} - {exc.detail}")
    
    error_response = ErrorResponse(
        error="http_error",
        message=exc.detail,
        timestamp=time.time()
    )
    
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.dict()
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    请求验证异常处理器
    
    Args:
        request: 请求对象
        exc: 验证异常对象
        
    Returns:
        错误响应
    """
    logger.warning(f"请求验证失败: {exc.errors()}")
    
    error_response = ErrorResponse(
        error="validation_error",
        message="Invalid request format",
        details={"errors": exc.errors()},
        timestamp=time.time()
    )
    
    return JSONResponse(
        status_code=422,
        content=error_response.dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """
    通用异常处理器
    
    Args:
        request: 请求对象
        exc: 异常对象
        
    Returns:
        错误响应
    """
    logger.error(f"未处理的异常: {sanitize_error_message(exc)}")
    
    error_response = ErrorResponse(
        error="internal_error",
        message="Internal server error",
        timestamp=time.time()
    )
    
    return JSONResponse(
        status_code=500,
        content=error_response.dict()
    )

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower()
    )