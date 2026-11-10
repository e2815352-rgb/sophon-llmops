"""
Flask 应用工厂与核心生命周期管理模块

本模块负责整个 Flask 应用程序的初始化、配置加载、第三方扩展组件绑定以及业务蓝图的动态注册。
采用工厂模式（Application Factory Pattern）设计，以支持多环境隔离部署并有效规避循环导入问题。

主要职责包括:
1. 环境配置分发: 依据环境变量 `FLASK_ENV` 动态加载 `app.config` 映射类。
2. 扩展组件装配: 初始化并注入数据库 (SQLAlchemy)、缓存 (Redis) 等基础中间件。
3. 路由蓝图注册: 统一挂载各版本 API 业务流（如预测推理模块）。
4. 全局拦截兜底: 注册全局异常捕获器 (Error Handlers)，确保所有错误输出标准化为 JSON 响应。

使用示例:
    >>> from app import create_app
    >>>
    >>> app = create_app()

Author: 艾力
Version: 0.0.1
"""
import os

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from app.config import config_map
from app.prediction import model_v1_bp, model_v2_bp, model_v3_bp


def create_app() -> Flask:
    """应用工厂函数"""
    app = Flask(__name__)

    # 动态加载环境配置(默认本地开发环境;生产部署请设 FLASK_ENV=production)
    env = os.getenv('FLASK_ENV', 'development')
    app.config.from_object(config_map[env]())

    # 将组件动态绑定到当前 app
    # db.init_app(app)
    # redis_client.init_app(app)

    # 注册业务蓝图(v1 随机森林 / v2 fastText / v3 BERT)
    app.register_blueprint(model_v1_bp)
    app.register_blueprint(model_v2_bp)
    app.register_blueprint(model_v3_bp)

    # 注册钩子函数
    register_handlers(app)

    # 根路径首页(欢迎/健康页,便于浏览器直接访问根域名)
    @app.route('/')
    def index():
        return '<h1 style="color:red">Sophon LLMOps · 文本分类服务</h1>'

    # 交互演示页(前端:单条 + 批量,走上方分类接口)
    @app.route('/ui')
    def ui():
        return render_template('ui.html')

    return app


def register_handlers(app: Flask):
    """注册拦截钩子函数"""

    # @app.before_request
    # def check_auth():
    #     white_list = []
    #
    #     if request.endpoint not in white_list:
    #         token = request.headers.get('Authorization')
    #         if not token:
    #             return jsonify({'code': 401, 'msg': '请提供身份认证信息'}), 401

    @app.after_request
    def add_cors_headers(response):
        # 动态修改 HTTP 头，解决跨域问题
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
        return response

    @app.errorhandler(Exception)
    def handle_exception(e):
        # 拦截标准 HTTP 错误（如：4xx 错误）
        if isinstance(e, HTTPException):
            return jsonify({'code': e.code, 'message': e.description}), e.code

        # 拦截业务层未捕获的异常
        return jsonify({'code': 500, 'message': '服务器维护中请稍后尝试'}), 500
